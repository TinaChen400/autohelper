"""Evening incidents: recover evidence without accepting partial/changed audio."""
import json
from pathlib import Path
import shutil
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
from audio_lab.observed_segments import player_window
from audio_lab.segment_session import segment
from continuous_runner import ContinuousRunner
from integrated_app import RecordedWorkflow
from playback import read_players
from tests.test_observed_segments import capture

ROOT=Path(__file__).resolve().parents[1]


class EveningRecoveryTests(unittest.TestCase):
    def test_known_duration_survives_failed_narrow_crop_with_fresh_consensus(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([['0:01 / 0:19',.99]],None)),fast_ui_ocr=True,
            timer_history={'Input':{'timer':(0,19),'state':'idle','geometry':((80,300),(5,20,30,30))}})
        with patch('playback.glyph_state',return_value='active'),patch('playback.duration_field_consensus',return_value=None):
            reading=read_players(detector,np.zeros((80,300,3),np.uint8),{'Input':SimpleNamespace(button=(5,20,30,30))})['Input']
        self.assertEqual((reading.current,reading.total),(1,19))
        self.assertGreaterEqual(detector.ocr.call_count,2)

    def test_missing_first_digits_use_transition_and_progress_not_none_as_zero(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            rows=capture(Path(temporary),('Input','A','B'),(8,5,4))
            for row in rows:
                if row['label']=='Input' and row['audio_seconds']<2:
                    row['readings']['Input'].update(current=None,total=None)
            window=player_window(rows,'Input','A')
            self.assertEqual(window['start_evidence'],'stopped_transition_and_progress_clock')
            # Losing the transition, or starting in the middle, stays invalid.
            rows=[r for r in rows if r['audio_seconds']>=2.5]
            rows[0]['readings']['Input'].update(current=None,total=None)
            with self.assertRaises(ValueError):player_window(rows,'Input','A')

    def test_wrong_idle_digit_needs_near_end_full_time_and_sustained_successor(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            rows=capture(Path(temporary),('Input','A','B'),(8,5,4))
            for row in rows:
                if row['readings']['Input']['state']=='idle' and row['audio_seconds']>=9:
                    row['readings']['Input']['current']=3
            self.assertEqual(player_window(rows,'Input','A')['end_evidence'],'near_end_and_sustained_successor')
            for row in rows:
                if row['readings']['Input']['state']=='active':row['readings']['Input']['current']=min(3,row['readings']['Input']['current'])
            with self.assertRaises(ValueError):player_window(rows,'Input','A')

    def test_true_partial_pause_does_not_borrow_successor_end(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            rows=capture(Path(temporary),('Input','A','B'),(8,5,4))
            for row in rows:
                if row['label']=='Input' and row['audio_seconds']>=5:
                    row['readings']['Input'].update(state='idle',current=4)
                if row['audio_seconds']>=9:row['readings']['Input']['current']=4
            with self.assertRaises(ValueError):player_window(rows,'Input','A')

    def test_runner_resumes_original_session_before_capture_instead_of_new_factory(self):
        event=threading.Event()
        flow=SimpleNamespace(finished=threading.Event(),remote_submitted=False,round_captured=False,
            stop_audio=Mock(),stop_recovery_observers=Mock(),log=Mock(),remote_status='pending')
        flow.run=Mock(side_effect=RuntimeError('timer unreadable'))
        flow.resume_incomplete_question=Mock(side_effect=lambda:event.set() or True)
        factory=Mock(return_value=flow)
        runner=ContinuousRunner(event,Mock(),factory,lambda:True,lambda:False)
        runner.wait=Mock(return_value=True)
        runner.run()
        factory.assert_called_once()
        flow.run.assert_called_once()
        flow.resume_incomplete_question.assert_called_once()

    def test_actual_resume_reuses_pcm_and_evaluation_without_starting_recorder(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);(folder/'whole.wav').write_bytes(b'original')
            flow=object.__new__(RecordedWorkflow)
            flow.audio_folder=folder;flow.question_marker=(('prompt','42'),('run','7'))
            flow.comparison_record=SimpleNamespace(data={'question_marker':flow.question_marker})
            flow.detector=SimpleNamespace(last_task_lines=[])
            flow.identity_relation=Mock(return_value='same')
            for name in ('stop_recovery_observers','stop_audio','refresh_observation_context','log',
                         'on_first_round_complete','start_audio','confirmed_first_round'):
                setattr(flow,name,Mock())
            flow.identify=Mock(return_value=(None,{}))
            flow.recover_current_question=Mock(return_value=True)
            with patch('rating_reader.question_marker',return_value=flow.question_marker),patch('audio_lab.capture_recovery.recover_capture',return_value=folder):
                self.assertTrue(flow.resume_incomplete_question())
            flow.start_audio.assert_not_called();flow.confirmed_first_round.assert_not_called()
            flow.on_first_round_complete.assert_called_once()
            flow.recover_current_question.assert_called_once()
            self.assertEqual((folder/'whole.wav').read_bytes(),b'original')

    def test_real_evening_captures_validate_without_rewriting_original_evidence(self):
        cases=(('195050_386668','recovery_attempts/failed_1'),
               ('203457_293390',''),('205501_004215',''))
        for name,attempt in cases:
            base=ROOT/'audio_lab/sessions'/('integrated_session_20261020_'+name)
            source=base/attempt
            if not (source/'whole.wav').exists():self.skipTest('Local evening evidence unavailable')
            with self.subTest(case=name,attempt=attempt),tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
                folder=Path(temporary)
                for filename in ('whole.wav','timeline.jsonl'):shutil.copy2(source/filename,folder/filename)
                shutil.copy2(base/'session.json',folder/'session.json')
                manifest=segment(folder)
                self.assertEqual(set(manifest['bounds_seconds']),{'Input','A','B'})
                for filename in ('whole.wav','timeline.jsonl'):
                    self.assertEqual((folder/filename).read_bytes(),(source/filename).read_bytes())

    def test_evening_failed_retry_restores_valid_first_attempt(self):
        from audio_lab.capture_recovery import recover_capture
        base=ROOT/'audio_lab/sessions/integrated_session_20261020_195050_386668'
        if not (base/'whole.wav').exists():self.skipTest('Local evening evidence unavailable')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);archive=folder/'recovery_attempts/failed_1';archive.mkdir(parents=True)
            for source,target in ((base,folder),(base/'recovery_attempts/failed_1',archive)):
                for name in ('whole.wav','timeline.jsonl','capture_status.json','session.json'):
                    if (source/name).exists():shutil.copy2(source/name,target/name)
            self.assertEqual(recover_capture(folder),archive)
            self.assertEqual((folder/'whole.wav').read_bytes(),(archive/'whole.wav').read_bytes())
            self.assertTrue((folder/'capture_restored.json').exists())


if __name__=='__main__':unittest.main()
