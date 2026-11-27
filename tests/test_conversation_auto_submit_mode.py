from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from conversation_auto import start_conversation


class AutoSubmitModeTests(unittest.TestCase):
    def test_reloaded_live_session_keeps_its_question_count(self):
        event=Mock();event.is_set.return_value=False;send=Mock()
        app=SimpleNamespace(select_window=Mock(return_value=1),activate=Mock(),detector=Mock(),
            conversation_auto_submit=False,conversation_sequence_start=5,
            start_task=lambda action:action(event,send))
        with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto') as factory:
            factory.return_value.run.return_value=False;start_conversation(app)
        send.assert_any_call('conversation_reset',5)
    def test_failed_resume_hint_is_not_reused_on_another_start(self):
        event=Mock();event.is_set.return_value=False
        app=SimpleNamespace(select_window=Mock(return_value=1),activate=Mock(),
            detector=Mock(),conversation_auto_submit=True,
            conversation_resume_folder='old_question',conversation_capture_resume_folder='old_capture',
            start_task=lambda action:action(event,Mock()))
        first=Mock();first.run.side_effect=RuntimeError('failed')
        second=Mock();second.run.return_value=False
        with patch('audio_lab.local_service.ensure_service'), \
                patch('conversation_auto.ConversationAuto',side_effect=[first,second]):
            with self.assertRaisesRegex(RuntimeError,'failed'):start_conversation(app)
            start_conversation(app)
        self.assertEqual(first.resume_source,'old_question')
        self.assertIsNone(second.resume_source)
        self.assertIsNone(second.capture_resume_source)

    def test_next_question_stays_in_one_task_without_another_start(self):
        from conversation_auto import QuestionChanged
        for results in ([True,False],[QuestionChanged('OCR mismatch'),False]):
            with self.subTest(results=results):
                event=Mock();event.is_set.return_value=False
                send=Mock();first=Mock();second=Mock()
                first.run.side_effect=[results[0]];second.run.return_value=results[1]
                first.next_identity=(('prompt','12345678'),('run','12345'))
                first.next_identity_patch=None
                start=Mock(side_effect=lambda action:action(event,send))
                app=SimpleNamespace(select_window=Mock(return_value=1),activate=Mock(),
                    detector=Mock(),conversation_auto_submit=True,start_task=start)
                with patch('audio_lab.local_service.ensure_service'), \
                        patch('conversation_auto.ConversationAuto',side_effect=[first,second]) as factory:
                    start_conversation(app)
                start.assert_called_once()
                self.assertEqual(factory.call_count,2)
                if results[0] is True:self.assertEqual(second.expected_start_identity,first.next_identity)

    def test_only_explicit_auto_mode_enables_candidate_submission(self):
        for enabled in (False,True):
            with self.subTest(enabled=enabled):
                event=Mock();event.is_set.return_value=False
                send=Mock()
                app=SimpleNamespace(select_window=Mock(return_value=1),activate=Mock(),
                    detector=Mock(),conversation_auto_submit=enabled,
                    start_task=lambda action:action(event,send))
                with patch('audio_lab.local_service.ensure_service'), \
                        patch('conversation_auto.ConversationAuto') as factory:
                    factory.return_value.run.return_value=False
                    start_conversation(app)
                self.assertIs(factory.call_args.kwargs['submit'],enabled)
                self.assertIs(factory.call_args.kwargs['allow_candidate_auto_submit'],enabled)
                self.assertIs(factory.call_args.kwargs['background_listening'],False)

    def test_explicit_submit_test_keeps_listening_and_candidate_analysis(self):
        event=Mock();event.is_set.return_value=False
        app=SimpleNamespace(select_window=Mock(return_value=1),activate=Mock(),detector=Mock(),
            conversation_auto_submit=True,conversation_test_before_submit=True,
            start_task=lambda action:action(event,Mock()))
        with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto') as factory:
            factory.return_value.run.return_value=False
            start_conversation(app)
        self.assertFalse(factory.call_args.kwargs['submit'])
        self.assertTrue(factory.call_args.kwargs['allow_candidate_auto_submit'])
        self.assertFalse(factory.call_args.kwargs['background_listening'])


if __name__=='__main__':unittest.main()
