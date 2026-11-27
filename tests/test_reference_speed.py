import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np

from conversation_reference import read_reference_schema,pause_dialogues_for_reference,capture_reference
from tests.test_conversation_reference import line


class ReferenceSpeedTests(unittest.TestCase):
    def test_header_reuses_visible_a_and_reads_b_once_before_reference_capture(self):
        from types import SimpleNamespace
        from tests.test_reference_fixed_workflow import rows
        image=np.zeros((100,100,3),np.uint8)
        a={'name':'A','control':'play a','timer':(93,93)}
        b={'name':'B','control':'pause','timer':(10,85)}
        flow=SimpleNamespace(reference_initial_view=(image,rows(),{'A':a}),
            scroll_page=Mock(),quick_dialogue_view=Mock(return_value=(image,[],{'B':b})),
            find=Mock(),observe=Mock(),click_player=Mock())
        pause_dialogues_for_reference(flow)
        flow.observe.assert_not_called();flow.find.assert_not_called()
        flow.quick_dialogue_view.assert_called_once()
        flow.click_player.assert_called_once_with(image,b)
        self.assertEqual([c.kwargs['down'] for c in flow.scroll_page.call_args_list],[True,False])

    def test_bound_initial_frame_avoids_another_scroll_grab_and_full_observation(self):
        flow=Mock();flow.identity=(('prompt','15098389'),('run','27937'))
        image=np.zeros((100,100,3),np.uint8)
        flow.detector.ui_lines.return_value=[line('Prompt #15098389 Run #27937',1,1),
            line('two versions read by a single speaker (Speaker 1).',1,20),line('Speaker 1 reference',1,40)]
        self.assertEqual(read_reference_schema(flow,image)[0],('Reference1',))
        flow.grab.assert_not_called();flow.scroll_page.assert_not_called();flow.observe.assert_not_called()

    def test_initial_gate_does_not_scroll_down_to_find_idle_b(self):
        from tests.test_conversation_start import StartTransitionTests
        flow=Mock();flow.observe.return_value=StartTransitionTests().frame()
        pause_dialogues_for_reference(flow)
        flow.find.assert_not_called();flow.click_player.assert_not_called()

    def test_noninitial_page_still_checks_both_players(self):
        flow=Mock();flow.observe.return_value=(None,[],{})
        flow.find.side_effect=[(None,{'control':'pause'}),(None,{'control':'play b'})]
        pause_dialogues_for_reference(flow)
        self.assertEqual([c.args[0] for c in flow.find.call_args_list],['A','B'])
        flow.click_player.assert_called_once()

    def native_flow(self,elapsed):
        flow=Mock();flow.capture_native_first_pass=True;flow.durations={};flow.completed_player_epochs={}
        flow.find.return_value=(None,{'name':'Reference1','timer':(0,0),'control':'play reference1'})
        flow.read_player.return_value=(None,{'name':'Reference1','timer':(elapsed,12),'control':'pause'})
        flow.wait_end.return_value=[{'monotonic':112,'current':12,'total':12,'control':'play reference1'}]
        return flow

    def test_lazy_reference_records_first_play_instead_of_a_second_full_replay(self):
        flow=self.native_flow(1)
        with patch('conversation_reference.time.monotonic',return_value=100):capture_reference(flow,'Reference1')
        flow.start_capture.assert_called_once_with('Reference1',revision='load')
        flow.click_player.assert_called_once();flow.finish_capture.assert_called_once()
        self.assertEqual(flow.find.call_count,1)
        flow.record.assert_not_called()
        self.assertTrue(flow.wait_end.call_args.kwargs['recording'])
        self.assertEqual(flow.finish_capture.call_args.kwargs['source'],'host_loopback_first_play')
        calls=[call[0] for call in flow.mock_calls]
        self.assertLess(calls.index('start_capture'),calls.index('click_player'))

    def test_late_metadata_never_turns_a_partial_clip_into_complete_audio(self):
        flow=self.native_flow(5)
        with patch('conversation_reference.time.monotonic',return_value=100):capture_reference(flow,'Reference1')
        flow.finish_capture.assert_not_called();flow.stop_capture.assert_called_once()
        flow.record.assert_called_once_with('Reference1')

    def test_stop_during_first_play_preserves_stop_and_does_not_replay(self):
        from human_mouse import Cancelled
        flow=self.native_flow(1);flow.click_player.side_effect=Cancelled('Esc')
        with self.assertRaises(Cancelled):capture_reference(flow,'Reference1')
        flow.stop_capture.assert_called_once();flow.record.assert_not_called()

    def test_first_pass_uses_real_archived_wav_and_production_finalizer(self):
        import shutil,wave
        from conversation_auto import ConversationAuto
        source=Path(__file__).resolve().parents[1]/'artifacts/conversation_auto/20261104_202327_770524/Reference1.wav'
        if not source.exists():self.skipTest('archived reference is unavailable')
        flow=self.native_flow(1)
        with tempfile.TemporaryDirectory() as root:
            flow.folder=Path(root);flow.current_capture_folder=Path(root)/'capture_Reference1_retry_load'
            flow.current_capture_folder.mkdir()
            shutil.copy2(source,flow.current_capture_folder/'whole.wav')
            with wave.open(str(source)) as audio:
                peak=int(np.max(np.abs(np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').astype(np.int32))))
            (flow.current_capture_folder/'capture_status.json').write_text(json.dumps({'state':'saved','pcm_peak':peak}))
            flow.finish_capture=lambda *args,**kwargs:ConversationAuto.finish_capture(flow,*args,**kwargs)
            with patch('conversation_reference.time.monotonic',return_value=100):capture_reference(flow,'Reference1')
            self.assertEqual(hashlib.sha256((flow.folder/'Reference1.wav').read_bytes()).hexdigest(),
                hashlib.sha256(source.read_bytes()).hexdigest())
            proof=json.loads((flow.folder/'Reference1_playback.json').read_text())
            self.assertTrue(proof['complete_playback_observed'])
            self.assertEqual(proof['source'],'host_loopback_first_play')


if __name__=='__main__':unittest.main()
