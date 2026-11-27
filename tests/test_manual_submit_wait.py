import unittest
from unittest.mock import Mock, patch
from conversation_auto import ConversationAuto


class ManualSubmitWaitTests(unittest.TestCase):
    def test_unreadable_full_page_marker_uses_fresh_header_reader(self):
        flow=self.flow();flow.event.wait.side_effect=[False,False]
        marker=(('prompt','13471302'),('run','28320'))
        flow.detector.read_question_marker.return_value=marker
        with patch('conversation_auto.question_marker',return_value=()), \
                patch('conversation_auto.marker_matches',side_effect=lambda a,b:a==b):
            self.assertTrue(flow.wait_for_manual_submit())
        self.assertEqual(flow.next_identity,marker)
        flow.detector.read_question_marker.assert_called_with('image',fresh=True)
        flow.mouse.click_box.assert_not_called()

    def test_auto_submit_scrolls_to_header_and_records_confirmed_new_question(self):
        import json,tempfile
        from pathlib import Path
        flow=self.flow();flow.scroll_page=Mock()
        flow.event.wait.side_effect=[False,False]
        with tempfile.TemporaryDirectory() as tmp:
            flow.folder=Path(tmp)
            path=flow.folder/'submit_attempt.json'
            path.write_text(json.dumps({'outcome':'unknown'}),encoding='utf-8')
            with patch('conversation_auto.question_marker',return_value=('new',)), \
                    patch('conversation_auto.marker_matches',side_effect=lambda a,b:a==b):
                self.assertTrue(flow.wait_for_manual_submit(after_automatic_submit=True))
            self.assertEqual(json.loads(path.read_text())['outcome'],'confirmed_new_question')
        flow.scroll_page.assert_called_once_with('image',down=False,notches=24)
        flow.mouse.click_box.assert_not_called()

    def flow(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.hwnd=123
        flow.identity=('old',)
        flow.event=Mock()
        flow.grab=Mock(return_value=('image',None))
        flow.detector=Mock()
        flow.detector.ocr.return_value=([],None)
        flow.status=Mock()
        flow.mouse=Mock()
        return flow

    def test_waits_without_clicking_until_new_question_is_stable(self):
        flow=self.flow()
        flow.event.wait.side_effect=[False,False,False,False]
        with patch('conversation_auto.question_marker',side_effect=[('old',),('new',),('old',),('new',),('new',)]):
            flow.event.wait.side_effect=[False]*5
            with patch('conversation_auto.marker_matches',side_effect=lambda a,b:a==b):
                self.assertTrue(flow.wait_for_manual_submit())
        flow.mouse.click_box.assert_not_called()
        self.assertEqual(flow.grab.call_count,5)

    def test_explicit_stop_leaves_manual_wait_without_clicking(self):
        flow=self.flow();flow.event.wait.return_value=True
        self.assertFalse(flow.wait_for_manual_submit())
        flow.grab.assert_not_called();flow.mouse.click_box.assert_not_called()

    def test_agent_submit_ack_reveals_header_once_without_clicking_submit(self):
        flow=self.flow();flow.direct_audio_review=True;flow.agent_submission_observed=True
        flow.scroll_page=Mock();flow.mark_phase=Mock();flow.delivery_only_form=False
        flow.event.wait.side_effect=[False,False,False]
        marker=(('prompt','13471302'),('run','28320'))
        flow.detector.read_question_marker.return_value=marker
        with patch('conversation_auto.marker_matches',side_effect=lambda a,b:a==b):
            self.assertTrue(flow.wait_for_manual_submit())
        flow.scroll_page.assert_called_once_with('image',down=False,notches=24)
        flow.mouse.click_box.assert_not_called()
        self.assertEqual(flow.next_identity,marker)

    def test_agent_ack_without_a_new_identity_cannot_advance(self):
        flow=self.flow();flow.direct_audio_review=True;flow.agent_submission_observed=True
        flow.scroll_page=Mock();flow.mark_phase=Mock();flow.delivery_only_form=False
        marker=(('prompt','13471302'),('run','28320'));flow.identity=marker
        flow.detector.read_question_marker.return_value=marker
        flow.event.wait.side_effect=[False,False,True]
        with patch('conversation_auto.marker_matches',side_effect=lambda a,b:a==b):
            self.assertFalse(flow.wait_for_manual_submit())
        flow.scroll_page.assert_called_once();flow.mouse.click_box.assert_not_called()
        self.assertFalse(hasattr(flow,'next_identity'))


if __name__=='__main__':unittest.main()
