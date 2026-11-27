"""Fresh crop verification must precede recovery-budget checks; no real UI."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np
from conversation_auto import ConversationAuto,PlayerRecognitionLimit


class HoverPlayerPollTests(unittest.TestCase):
    def flow(self,folder):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.folder=Path(folder);flow.identity=(('prompt','16454297'),('run','32551'))
        flow.player_layout_identity=flow.identity
        flow.player_supplement_scans=2;flow.rebound_player_names={'A'}
        flow.layout_recovery_checkpoints={'A':{'current':0,'total':93,'revision':0}}
        flow.player_action_revisions={'A':0}
        image=np.full((900,1600,3),255,np.uint8)
        anchor={'name':'A','header':(717,627,121,26),'button':(731,724,50,21),
                'control':'play a','timer':(0,93),'heard_full':True}
        flow.grab=Mock(return_value=(image,None));flow.hwnd=1
        flow.mouse=Mock();flow.detector=Mock();flow.detector.ui_lines.return_value=[]
        flow.publish_player_observation=Mock()
        return flow,image,anchor

    def test_hover_with_exhausted_rebind_budget_uses_fresh_local_ocr(self):
        with tempfile.TemporaryDirectory() as folder:
            flow,image,anchor=self.flow(folder)
            flow.charge_player_supplement=Mock(side_effect=AssertionError('Must verify crop before charging'))
            with patch('player_clock_templates.read',return_value=None), \
                    patch('player_timeline_state.read',return_value=None), \
                    patch('conversation_auto.player_rows',return_value={'A':dict(anchor)}), \
                    patch('player_clock_templates.teach'):
                actual_image,player=flow.read_player(anchor,_pixel_retry=2)
            self.assertIs(actual_image,image);self.assertEqual(player['timer'],(0,93))
            self.assertEqual(player['control'],'play a')
            flow.charge_player_supplement.assert_not_called()
            flow.mouse.click_box.assert_not_called()

    def test_actual_unreadable_crop_still_enforces_recovery_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            flow,image,anchor=self.flow(folder)
            flow.charge_player_supplement=Mock(side_effect=PlayerRecognitionLimit('still unreadable'))
            with patch('player_clock_templates.read',return_value=None), \
                    patch('player_timeline_state.read',return_value=None), \
                    patch('conversation_auto.player_rows',return_value={}):
                with self.assertRaises(PlayerRecognitionLimit):flow.read_player(anchor,_pixel_retry=2)
            flow.charge_player_supplement.assert_called_once()
            flow.mouse.click_box.assert_not_called()
            flow.publish_player_observation.assert_not_called()


if __name__=='__main__':unittest.main()
