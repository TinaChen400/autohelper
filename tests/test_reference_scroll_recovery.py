"""Replay the saved scrolled reference page; all navigation/input is virtual."""
from copy import deepcopy
import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2
import numpy as np
from conversation_auto import ConversationAuto,PlayerRecognitionLimit,QuestionChanged,player_rows
from rating_reader import question_marker

class ReferenceScrollRecoveryTests(unittest.TestCase):
    def case(self,folder):
        fixtures=Path(__file__).parent/'fixtures'
        data=json.loads((fixtures/'nov16_reference_scrolled.json').read_text(encoding='utf-8'))
        image=cv2.imread(str(fixtures/'nov16_reference_scrolled.png'))
        lines=[(np.asarray(r['box']),r['text'],r['score']) for r in data['lines']]
        flow=ConversationAuto.__new__(ConversationAuto);flow.folder=Path(folder)
        flow.identity=tuple(tuple(x) for x in data['identity']);flow.player_layout_identity=flow.identity
        flow.capture=None;flow.status=Mock();flow.mouse=Mock();flow.same_identity_pixels=Mock(return_value=False)
        flow.bind_identity_pixels=Mock();flow.detector=Mock();flow.detector.read_question_marker.return_value=()
        flow.player_pixel_cache={'A':{'player':{'timer':(31,70)}}}
        flow.observe=Mock(return_value=(image,lines,deepcopy(data['players'])))
        fresh=deepcopy(data['players']);fresh['A']['button'][1]+=20;fresh['A']['header'][1]+=20
        marker='Prompt #'+dict(flow.identity)['prompt']+' Run #'+dict(flow.identity)['run']
        header=(np.array([[1300,150],[1500,150],[1500,170],[1300,170]]),marker,.99)
        flow.top=Mock(return_value=(image,lines+[header],fresh))
        return flow,image,lines,data,fresh

    def test_actual_saved_frame_has_players_but_question_badge_is_offscreen(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            f,image,lines,data,fresh=self.case(tmp)
            self.assertEqual(question_marker(lines),())
            self.assertIn('A',player_rows(lines,image))
            self.assertEqual(data['players']['A']['timer'],[34,70])
            result=f.recover_player_layout('A')
            self.assertEqual(result['button'],fresh['A']['button'])
            f.top.assert_called_once();f.bind_identity_pixels.assert_called_once()
            self.assertEqual(f.player_supplement_scans,0)
            self.assertIsNone(f.capture)

    def test_changed_question_after_header_navigation_is_never_accepted(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            f,image,lines,data,fresh=self.case(tmp)
            header=(np.array([[10,10],[400,10],[400,30],[10,30]]),'Prompt #15563487 Run #29214',.99)
            f.top.return_value=(image,lines+[header],fresh)
            with self.assertRaises(QuestionChanged):f.recover_player_layout('A')
            f.bind_identity_pixels.assert_not_called()

    def test_saved_failure_reaches_the_production_header_navigation_without_clicking(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            f,image,lines,data,fresh=self.case(tmp)
            restored=f.top.return_value
            f.top=ConversationAuto.top.__get__(f,ConversationAuto)
            f.observe.side_effect=[(image,lines,data['players']),(image,lines,data['players']),restored]
            f.scroll_page=Mock();f.mouse=Mock()
            result=f.recover_player_layout('A')
            self.assertEqual(result['button'],fresh['A']['button'])
            f.scroll_page.assert_called_once_with(image,down=False,notches=24)
            f.mouse.click_box.assert_not_called()
            self.assertEqual(f.observe.call_count,3)

    def test_remaining_identity_and_player_failures_are_reported_separately(self):
        for reason in ('question_identity_unreadable','player_missing','duration_changed'):
            with self.subTest(reason=reason),tempfile.TemporaryDirectory(dir='artifacts') as tmp:
                f,image,lines,data,fresh=self.case(tmp)
                frame,header,players=f.top.return_value
                if reason=='question_identity_unreadable':header=lines
                elif reason=='player_missing':
                    players.pop('A')
                    f.observe.return_value=(frame,header,players)
                else:players['A']['timer'][1]=71
                f.top.return_value=(frame,header,players)
                with self.assertRaises(PlayerRecognitionLimit):f.recover_player_layout('A')
                result=json.loads((f.folder/'player_layout_recovery_failure.json').read_text(encoding='utf-8'))
                self.assertEqual(result['reason'],reason)
                self.assertFalse(getattr(f,'rebound_player_names',set()))

    def test_saved_reference_page_scrolls_to_b_instead_of_failing_at_header(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            f,_,_,_,_=self.case(tmp)
            fixtures=Path(__file__).parent/'fixtures'
            data=json.loads((fixtures/'nov16_reference_b_below_fold.json').read_text(encoding='utf-8'))
            image=cv2.imread(str(fixtures/'nov16_reference_b_below_fold.png'))
            lines=[(np.asarray(r['box']),r['text'],r['score']) for r in data['lines']]
            self.assertNotIn('B',player_rows(lines,image))
            f.same_identity_pixels.return_value=True
            f.player_pixel_cache={'B':{'player':{'timer':(47,47)}}}
            b={'name':'B','header':[580,620,101,21],'button':[588,700,41,18],
               'control':'play b','timer':(47,47),'heard_full':True}
            f.observe.side_effect=[(image,lines,data['players']),(image,[],{'B':b})]
            f.scroll_page=Mock();f.mouse=Mock()
            self.assertEqual(f.recover_player_layout('B'),b)
            f.scroll_page.assert_called_once_with(image,down=True,notches=3)
            f.mouse.click_box.assert_not_called()

    def test_b_navigation_keeps_the_original_twelve_frame_limit(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            f,image,lines,data,_=self.case(tmp)
            f.same_identity_pixels.return_value=True
            f.scroll_page=Mock();f.mouse=Mock()
            f.observe.return_value=(image,lines,{k:v for k,v in data['players'].items() if k!='B'})
            with self.assertRaises(PlayerRecognitionLimit):f.recover_player_layout('B')
            self.assertEqual(f.scroll_page.call_count,12)
            f.mouse.click_box.assert_not_called()

    def test_b_navigation_rejects_a_different_question(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            f,image,lines,data,_=self.case(tmp)
            f.same_identity_pixels.side_effect=[True,False]
            header=(np.array([[10,10],[400,10],[400,30],[10,30]]),
                    'Prompt #99999999 Run #99999',.99)
            f.observe.side_effect=[(image,lines,{k:v for k,v in data['players'].items() if k!='B'}),(image,[header],{})]
            f.scroll_page=Mock();f.mouse=Mock()
            with self.assertRaises(QuestionChanged):f.recover_player_layout('B')
            self.assertEqual(f.scroll_page.call_count,1)
            f.mouse.click_box.assert_not_called()

    def test_five_question_worker_reuses_shared_navigation_without_recursive_recovery(self):
        from tests.test_conversation_continuous_mode import ContinuousModeTests
        from conversation_auto import start_conversation
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flows=[]
            for index in range(5):
                folder=Path(tmp)/str(index);folder.mkdir()
                f,image,lines,data,_=self.case(folder)
                f.same_identity_pixels.return_value=True
                f.scroll_page=Mock();f.mouse=Mock()
                f.player_pixel_cache={'B':{'player':{'timer':(0,72)}}}
                players={k:v for k,v in data['players'].items() if k!='B'}
                b=deepcopy(data['players']['B']);b['button'][1]=600;b['header'][1]=520
                f.observe.side_effect=[(image,lines,players),(image,[],{'B':b})]
                f.find_visible_player=Mock(wraps=f.find_visible_player)
                def run(flow=f,expected=b):
                    self.assertEqual(flow.recover_player_layout('B'),expected)
                    flow.find_visible_player.assert_called_once()
                    flow.mouse.click_box.assert_not_called()
                    return True
                f.run=run;f.next_identity=(('prompt',str(15563535+index)),('run','29214'))
                f.next_identity_patch=None
                flows.append(f)
            event=Mock();event.is_set.return_value=False
            send=Mock();app=ContinuousModeTests().app(event,send);app.question_limit=5
            with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',side_effect=flows):
                start_conversation(app)
            self.assertEqual([c.args[1] for c in send.call_args_list if c.args[0]=='conversation_reset'],[1,2,3,4,5])
            app.start_task.assert_called_once()

if __name__=='__main__':unittest.main()
