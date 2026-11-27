from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np
from pathlib import Path
import tempfile
from playback import Reading,read_players_quick


class ShortPollingTests(unittest.TestCase):
    def test_short_chain_uses_bounded_reader_through_started_and_ended_states(self):
        from workflow import Workflow
        with tempfile.TemporaryDirectory() as tmp:
            flow=object.__new__(Workflow)
            flow.known_readings={'B':Reading('idle',1,1)}
            flow.targets={'B':SimpleNamespace(button=(5,20,30,30))}
            flow.directory=Path(tmp);flow.detector=Mock()
            flow.snapshot=Mock(return_value=np.zeros((80,300,3),np.uint8))
            flow.check_page=Mock();flow.log=Mock();flow.preview=Mock();flow.status=Mock()
            flow.mouse=SimpleNamespace(wait=Mock(),wait_observation=Mock())
            flow.identity=None;flow.observation_only_playback=True;flow.validation_probe_disabled=True
            rows=[{'B':Reading('active',0,1)},{'B':Reading('idle',1,1)},{'B':Reading('idle',1,1)}]
            with patch('workflow.read_players_quick',side_effect=rows) as quick,patch('workflow.read_players') as slow:
                flow.await_chain(('B',))
            self.assertEqual(quick.call_count,3)
            slow.assert_not_called()
            self.assertTrue(any(call.args[0]=='chain_completed' for call in flow.log.call_args_list))

    def test_zero_duration_flag_is_fresh_not_left_from_a_previous_frame(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([['0:00 / 0:00',.99]],None)))
        image=np.zeros((80,300,3),np.uint8);targets={'B':SimpleNamespace(button=(5,20,30,30))}
        with patch('playback.glyph_state',return_value='active'):
            read_players_quick(detector,image,targets,{})
            self.assertIn('B',detector.zero_duration_players)
            detector.ocr.return_value=([['0:00 / 0:01',.99]],None)
            read_players_quick(detector,image,targets,{'B':Reading('idle',1,1)})
            self.assertNotIn('B',detector.zero_duration_players)

    def test_unreadable_frame_has_bounded_ocr_and_no_invented_clock(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([],None)))
        with patch('playback.glyph_state',return_value='active'):
            reading=read_players_quick(detector,np.zeros((80,300,3),np.uint8),
                {'B':SimpleNamespace(button=(5,20,30,30))},{'B':Reading('idle',1,1)})['B']
        self.assertEqual(detector.ocr.call_count,4)
        self.assertEqual((reading.state,reading.current,reading.total),('active',None,None))

    def test_conflicting_duration_is_not_replaced_with_history(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([['0:00 / 0:03',.99]],None)))
        with patch('playback.glyph_state',return_value='active'):
            reading=read_players_quick(detector,np.zeros((80,300,3),np.uint8),
                {'B':SimpleNamespace(button=(5,20,30,30))},{'B':Reading('idle',1,1)})['B']
        self.assertIsNone(reading.total)

    def test_fresh_short_clock_is_kept(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([['0:00 / 0:01',.99]],None)))
        with patch('playback.glyph_state',return_value='active'):
            reading=read_players_quick(detector,np.zeros((80,300,3),np.uint8),
                {'B':SimpleNamespace(button=(5,20,30,30))},{'B':Reading('idle',1,1)})['B']
        self.assertEqual((reading.current,reading.total),(0,1))
        self.assertEqual(detector.ocr.call_count,2)
