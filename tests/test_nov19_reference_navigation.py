"""Replay the native-reference navigation failure on saved pixels only."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import cv2,numpy as np
from conversation_auto import ConversationAuto,PlayerRecognitionLimit,QuestionChanged
from conversation_reference import reference_rows
from player_pixel_cache import remember

class ReferenceNavigationTests(unittest.TestCase):
    def case(self,folder):
        fixtures=Path(__file__).parent/'fixtures'
        image=cv2.imread(str(fixtures/'nov19_reference_navigation.png'))
        data=json.loads((fixtures/'nov19_reference_navigation.json').read_text(encoding='utf-8-sig'))
        lines=[(np.asarray(row['box']),row['text'],row['score']) for row in data['lines']]
        flow=ConversationAuto.__new__(ConversationAuto);flow.folder=Path(folder)
        flow.identity=(('prompt','15098188'),('run','31462'));flow.mouse=Mock(interference_count=0)
        flow.same_identity_pixels=Mock(return_value=True);flow.hwnd=1
        flow.grab=Mock(return_value=(image,None));flow.observe=Mock(return_value=(image,lines,data['players']))
        old=copy.deepcopy(data['players']['Reference2']);old['header'][1]+=230;old['button'][1]+=230
        remember(flow,np.roll(image,230,axis=0),old,state_verified=True)
        flow.rebound_player_names={'Reference2'}
        flow.charge_player_supplement=Mock(side_effect=PlayerRecognitionLimit('already rebound without advancement'))
        flow.find_visible_player=Mock(wraps=flow.find_visible_player)
        return flow,image,lines

    def test_same_reference_after_scroll_does_not_consume_failed_rebind_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            flow,image,lines=self.case(tmp)
            with patch('player_layout_tracking.relocate',return_value=None),\
                 patch('player_visual_profiles.same_text_pixels',return_value=False):
                _,player=flow.find('Reference2')
            self.assertEqual(player['timer'],[15,15])
            self.assertEqual(player['header'][1],472)
            flow.find_visible_player.assert_called_once_with('Reference2',verify_identity=True)
            flow.charge_player_supplement.assert_not_called()
            flow.mouse.click_box.assert_not_called()

    def test_real_failure_frame_has_both_native_controls_and_paused_dialogue(self):
        with tempfile.TemporaryDirectory() as tmp:
            flow,image,lines=self.case(tmp)
            rows=reference_rows(lines,image)
            self.assertEqual(rows['Reference1']['timer'],(8,8))
            self.assertEqual(rows['Reference2']['timer'],(15,15))
            self.assertEqual(flow.observe()[2]['A']['control'],'resume')

    def test_question_change_is_not_ordinary_native_navigation(self):
        with tempfile.TemporaryDirectory() as tmp:
            flow,_,_=self.case(tmp);flow.same_identity_pixels.return_value=False
            flow.detector=Mock();flow.detector.read_question_marker.return_value=(('prompt','99999999'),('run','31462'))
            with self.assertRaises(QuestionChanged):flow.find('Reference2')
            flow.find_visible_player.assert_not_called()

    def test_native_record_does_not_revisit_dialogue_when_already_isolated(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.identity=(('prompt','15098188'),('run','31462'));flow.mouse=Mock(interference_count=4)
        flow.reference_capture_scope=(flow.identity,4);flow.find=Mock()
        with patch('conversation_replay.ReplayDriver') as driver:
            flow.pause_other_player('Reference1');flow.pause_other_player('Reference2')
        flow.find.assert_not_called();driver.assert_not_called()

    def test_manual_input_invalidates_isolation_but_normal_dialogue_still_pauses_other(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.identity=(('prompt','15098188'),('run','31462'));flow.mouse=Mock(interference_count=5)
        flow.reference_capture_scope=(flow.identity,4);flow.find=Mock(return_value=(None,{'name':'A'}))
        with patch('conversation_replay.ReplayDriver') as driver:
            flow.pause_other_player('Reference2')
            flow.find.assert_called_once_with('A');driver.return_value.pause.assert_called_once()
        flow.find.reset_mock();flow.reference_capture_scope=(flow.identity,5)
        with patch('conversation_replay.ReplayDriver'):
            flow.pause_other_player('A')
        flow.find.assert_called_once_with('B')
