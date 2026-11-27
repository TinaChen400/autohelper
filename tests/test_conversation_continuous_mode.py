import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from conversation_auto import start_conversation,QuestionChanged


class ContinuousModeTests(unittest.TestCase):
    def app(self,event,send):
        return SimpleNamespace(select_window=Mock(return_value=1),activate=Mock(),detector=Mock(),
            conversation_continuous=True,conversation_auto_submit=True,
            start_task=Mock(side_effect=lambda work:work(event,send)))

    def flow(self,result=True):
        flow=Mock();flow.run.return_value=result
        flow.next_identity=(('prompt','12345678'),('run','12345'))
        flow.next_identity_patch=None
        return flow

    def test_more_than_two_questions_keep_same_worker_and_increment_counter(self):
        event=Mock();event.is_set.return_value=False;send=Mock();app=self.app(event,send)
        flows=[self.flow() for _ in range(4)]+[self.flow(False)]
        with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',side_effect=flows):
            start_conversation(app)
        self.assertEqual([c.args[1] for c in send.call_args_list if c.args[0]=='conversation_reset'],[1,2,3,4,5])
        self.assertEqual(flows[1].expected_start_identity,flows[0].next_identity)
        app.start_task.assert_called_once()

    def test_pre_submit_failure_resumes_saved_analysis_without_new_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name in ('conversation_review.json','A.wav','B.wav'):(folder/name).touch()
            event=Mock();event.is_set.return_value=False;event.wait.return_value=False
            app=self.app(event,Mock());first=self.flow();first.folder=folder
            first.run.side_effect=RuntimeError('temporary paint lag');second=self.flow(False)
            with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',side_effect=[first,second]):
                start_conversation(app)
            self.assertEqual(second.resume_source,folder)
            app.start_task.assert_called_once()

    def test_capture_failure_retains_partial_recordings_for_next_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'A.wav').touch()
            event=Mock();event.is_set.return_value=False;event.wait.return_value=False
            send=Mock();app=self.app(event,send);first=self.flow();first.folder=folder
            first.run.side_effect=RuntimeError('B playback temporarily unreadable');second=self.flow(False)
            with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',side_effect=[first,second]):
                start_conversation(app)
            self.assertEqual(second.capture_resume_source,folder)
            self.assertIsNone(second.resume_source)
            self.assertEqual([c.args[1] for c in send.call_args_list if c.args[0]=='conversation_reset'],[1,1])

    def test_after_submit_error_only_checks_transition_never_reruns_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'submit_attempt.json').write_text('{}')
            event=Mock();event.is_set.return_value=False;event.wait.return_value=False
            app=self.app(event,Mock());first=self.flow();first.folder=folder
            first.run.side_effect=RuntimeError('transition temporarily unreadable')
            first.wait_for_manual_submit.return_value=True;second=self.flow(False)
            with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',side_effect=[first,second]) as factory:
                start_conversation(app)
            first.run.assert_called_once();first.wait_for_manual_submit.assert_called_once_with(after_automatic_submit=True)
            self.assertEqual(factory.call_count,2)

    def test_stop_during_retry_wait_exits_without_starting_another_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            event=Mock();event.is_set.return_value=False;event.wait.return_value=True
            app=self.app(event,Mock());flow=self.flow();flow.folder=Path(tmp)
            flow.run.side_effect=RuntimeError('temporary')
            with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',return_value=flow) as factory:
                start_conversation(app)
            self.assertEqual(factory.call_count,1)

    def test_explicit_validation_limit_remains_bounded(self):
        event=Mock();event.is_set.return_value=False;app=self.app(event,Mock());app.question_limit=1
        with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',return_value=self.flow()) as factory:
            start_conversation(app)
        self.assertEqual(factory.call_count,1)

    def test_unstable_transition_is_bounded_without_endless_restarts(self):
        event=Mock();event.is_set.return_value=False;event.wait.return_value=False
        app=self.app(event,Mock())
        flows=[self.flow() for _ in range(4)]
        for flow in flows:flow.run.side_effect=QuestionChanged('unstable badge')
        flows.append(self.flow(False))
        with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',side_effect=flows):
            with self.assertRaisesRegex(RuntimeError,'不再无限重读'):start_conversation(app)
        event.wait.assert_not_called()
        app.start_task.assert_called_once()
