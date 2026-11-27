"""Remaining Oct 20 incidents: recorder lifecycle, real silence, stale OCR."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import wave

import cv2
import numpy as np
from audio_lab.durable_io import write_json
from audio_lab.segment_session import segment
from integrated_app import RecordedWorkflow
from playback import PlaybackEvidenceError,Reading,read_players
from tests.test_observed_segments import capture
from vision import Detector
from workflow import playback_control_difference

ROOT=Path(__file__).resolve().parents[1]


class RemainingEveningTests(unittest.TestCase):
    def test_truncated_original_prompt_is_replaced_by_fresh_native_header_before_capture(self):
        flow=object.__new__(RecordedWorkflow);flow.log=Mock()
        native=[(None,'Prompt 10773733 Run 25130',.99)]
        flow.detector=SimpleNamespace(last_task_lines=[(None,'Prompt 1 Run 25130',.99)],
            read_question_marker=Mock(return_value=(('prompt','10773733'),('run','25130'))),last_marker_lines=native)
        result=flow.capture_question_marker(np.zeros((50,100,3),np.uint8))
        self.assertEqual(dict(result),{'prompt':'10773733','run':'25130'})
        from rating_reader import question_marker
        self.assertEqual(dict(question_marker(flow.detector.last_task_lines)),dict(result))

    def test_unreadable_full_header_never_binds_recording_to_a_fragment(self):
        from workflow import LocationUnconfirmed
        flow=object.__new__(RecordedWorkflow);flow.log=Mock()
        flow.detector=SimpleNamespace(last_task_lines=[(None,'Prompt 1 Run 25130',.99)],
            read_question_marker=Mock(return_value=(('prompt','1'),('run','25130'))))
        with self.assertRaises(LocationUnconfirmed):flow.capture_question_marker(None)

    def test_atomic_publish_retries_sharing_violation_without_losing_old_json(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            path=Path(temporary)/'state.json';write_json(path,{'state':'old'})
            original=os.replace;calls=[]
            def publish(a,b):
                calls.append(a)
                if len(calls)<3:
                    self.assertEqual(json.loads(path.read_text()),{'state':'old'})
                    raise PermissionError('transient reader lock')
                original(a,b)
            with patch('audio_lab.durable_io.os.replace',side_effect=publish),patch('audio_lab.durable_io.time.sleep'):
                write_json(path,{'state':'new'})
            self.assertEqual(json.loads(path.read_text()),{'state':'new'})
            self.assertEqual(len(calls),3)

    def test_recorder_continues_pcm_when_status_file_is_temporarily_locked(self):
        from audio_lab import live_capture
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            root=Path(temporary);folder=root/'sessions/capture';folder.mkdir(parents=True)
            class Source:
                calls=0
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def record(self,**kwargs):
                    self.calls+=1
                    if self.calls==15:(folder/'STOP').touch()
                    return np.full((4800,2),.1)
            source=Source();speaker=SimpleNamespace(id='device',name='Device');failed=[]
            def publish(path,data):
                if Path(path).name=='capture_status.json' and len(failed)<2:
                    failed.append(True);raise PermissionError('reader lock')
                write_json(path,data)
            with patch.object(live_capture,'ROOT',root),patch.object(live_capture,'write_json',side_effect=publish), \
                 patch.object(sys,'argv',['capture','--folder',str(folder),'--capture-id','fresh']), \
                 patch.dict(sys.modules,{'soundcard':SimpleNamespace(default_speaker=lambda:speaker,
                    get_microphone=lambda **kw:SimpleNamespace(recorder=lambda **kw:source))}), \
                 patch.object(live_capture.time,'monotonic',side_effect=[n*.11 for n in range(100)]), \
                 contextlib.redirect_stderr(io.StringIO()):
                live_capture.main()
            with wave.open(str(folder/'whole.wav')) as audio:self.assertEqual(audio.getnframes(),72000)
            state=json.loads((folder/'capture_status.json').read_text())
            self.assertEqual((state['state'],state['capture_id']),('saved','fresh'))

    def test_existing_pcm_cannot_be_overwritten_by_another_start(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            flow=object.__new__(RecordedWorkflow);flow.audio_folder=Path(temporary)
            (flow.audio_folder/'whole.wav').write_bytes(b'preserved PCM')
            with patch('integrated_app.subprocess.Popen') as launch:
                with self.assertRaises(PlaybackEvidenceError):flow.start_audio()
            launch.assert_not_called()
            self.assertEqual((flow.audio_folder/'whole.wav').read_bytes(),b'preserved PCM')

    def test_stale_ready_status_does_not_start_playback_on_a_new_recording(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            flow=object.__new__(RecordedWorkflow);flow.audio_folder=Path(temporary)
            flow.event=Mock();flow.event.is_set.side_effect=[False,True]
            process=Mock();process.poll.return_value=None
            def launch(*args,**kw):
                write_json(flow.audio_folder/'capture_status.json',{'state':'recording','capture_id':'old',
                    'audio_zero_monotonic':100,'seconds':4})
                return process
            try:
                with patch('integrated_app.subprocess.Popen',side_effect=launch),patch('integrated_app.time.sleep'):
                    with self.assertRaisesRegex(RuntimeError,'已取消'):flow.start_audio()
                self.assertFalse(hasattr(flow,'audio_zero'))
                self.assertFalse(flow.capture_active)
            finally:
                flow.audio_log.close();flow.follow_log.close()

    def test_dead_recorder_is_detected_even_when_no_player_timer_is_readable(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            flow=object.__new__(RecordedWorkflow);flow.audio_folder=Path(temporary)
            flow.capture_active=True;flow.audio_process=Mock();flow.audio_process.poll.return_value=1
            flow.log=Mock()
            write_json(flow.audio_folder/'capture_status.json',{'state':'failed','error':'device disconnected'})
            with self.assertRaisesRegex(PlaybackEvidenceError,'device disconnected'):
                flow.check_capture_signal({'Input':Reading('active')})
            self.assertTrue(flow.capture_process_failure)

    def test_failed_device_gets_one_concrete_restart_without_resetting_replay_budget(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            flow=object.__new__(RecordedWorkflow);flow.audio_folder=Path(temporary)
            write_json(flow.audio_folder/'capture_status.json',{'state':'failed'})
            for name in ('verify_recovery_identity','quiet_players','status','on_first_round_retry',
                         'log','confirmed_first_round','on_first_round_complete'):
                setattr(flow,name,Mock())
            flow.observe_players=Mock(return_value=(None,{}))
            self.assertTrue(flow.repair_failed_recorder_once('driver failure'))
            self.assertFalse(flow.repair_failed_recorder_once('driver failure'))
            self.assertEqual(flow.on_first_round_retry.call_count,1)
            self.assertEqual(flow.capture_replays_used,1)

    def test_long_leading_silence_is_kept_instead_of_cutting_at_first_word(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);capture(folder,('Input','A','B'),(8,5,4))
            with wave.open(str(folder/'whole.wav')) as audio:
                rate=audio.getframerate();data=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').copy()
            data[:4*rate]=0
            with wave.open(str(folder/'whole.wav'),'wb') as audio:
                audio.setparams((1,2,rate,0,'NONE','not compressed'));audio.writeframes(data.tobytes())
            result=segment(folder)
            self.assertLess(result['bounds_seconds']['Input'][0],1.1)
            with wave.open(str(folder/'Input.wav')) as audio:
                self.assertFalse(np.any(np.frombuffer(audio.readframes(2*rate),dtype='<i2')))

    def test_remote_browser_clock_changes_do_not_block_a_stable_play_control(self):
        before=np.zeros((300,600,3),np.uint8);after=before.copy();after[:80]=255
        self.assertEqual(playback_control_difference(before,after,(10,150,30,30)),0)
        after[150:180,70:200]=255
        self.assertGreater(playback_control_difference(before,after,(10,150,30,30)),2)

    def test_real_missing_pcm_is_reported_as_recorder_interruption(self):
        for name in ('170025_021297','195050_386668','210415_083137'):
            source=ROOT/'audio_lab/sessions'/('integrated_session_20261020_'+name)
            if not (source/'whole.wav').exists():self.skipTest('Local evening evidence unavailable')
            with self.subTest(case=name):
                with self.assertRaisesRegex(ValueError,'录音提前中断'):segment(source)

    def test_real_duration_failure_screenshots_now_read_literal_duration(self):
        for name,label,total in (('185705_105641','Input',9),('202741_146608','B',11),
                                 ('205816_536051','Input',6),('210018_184127','Input',11)):
            source=ROOT/'audio_lab/sessions'/('integrated_session_20261020_'+name)/('timer_unreadable_'+label+'.png')
            if not source.exists():self.skipTest('Local evening screenshot unavailable')
            with self.subTest(case=name):
                image=cv2.imread(str(source));detector=Detector();targets,_,_=detector.detect(image)
                value=read_players(detector,image,{label:targets[label]})[label]
                self.assertEqual(value.total,total)

    def test_duration_digit_conflict_is_resampled_without_restarting_the_question(self):
        from tests.test_playback_observation import PlaybackObservationTests
        clock=[0.]
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            flow=PlaybackObservationTests().delayed_metadata_flow(temporary,clock)
            flow.known_readings={'A':Reading('idle',0,4)}
            def read(*args):
                now=clock[0]
                return {'A':Reading('active',int(now),40 if 1<=now<2 else 4) if now<4 else Reading('idle',4,4)}
            with patch('workflow.time.monotonic',side_effect=lambda:clock[0]),patch('workflow.read_players',side_effect=read):
                flow.await_chain(('A',))
            self.assertIn('playback_duration_conflict',[call.args[0] for call in flow.log.call_args_list])
            self.assertIn('chain_completed',[call.args[0] for call in flow.log.call_args_list])


if __name__=='__main__':unittest.main()
