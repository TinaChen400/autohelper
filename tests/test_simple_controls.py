import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from integrated_app import IntegratedApp


class SimpleControlsTests(unittest.TestCase):
    def test_conversation_continue_keeps_completed_analysis_for_exact_question_recheck(self):
        import tempfile
        from pathlib import Path
        from task_modes import CONVERSATION
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name in ('conversation_review.json','A.wav','B.wav'):(folder/name).touch()
            app=self.app();app.task_mode=SimpleNamespace(get=lambda:CONVERSATION)
            app.conversation_workflow=SimpleNamespace(folder=folder)
            with patch('task_modes.route_selected_mode',return_value=True):app.continue_round()
            self.assertEqual(app.conversation_resume_folder,folder)
            app.resume_remote.assert_not_called()

    def app(self):
        app=object.__new__(IntegratedApp)
        app.status=Mock();app.resume_remote=Mock()
        app.task_future=Mock();app.task_future.done.return_value=True
        app.audio_workflow=SimpleNamespace(audio_folder='saved',
            analysis_started_at=None,analysis_done=threading.Event())
        return app

    def test_continue_uses_saved_question(self):
        app=self.app();app.continue_round()
        app.resume_remote.assert_called_once_with()

    def test_continue_waits_for_worker_exit(self):
        app=self.app();app.task_future.done.return_value=False
        app.continue_round();app.resume_remote.assert_not_called()

    def test_continue_waits_for_analysis_exit(self):
        app=self.app();app.audio_workflow.analysis_started_at=1
        app.continue_round();app.resume_remote.assert_not_called()

    def test_no_saved_question_does_not_silently_start_new_round(self):
        app=self.app();app.audio_workflow=None
        app.continue_round();app.resume_remote.assert_not_called()
        app.status.set.assert_called_once()
