import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from integrated_app import IntegratedApp,verify_manual_next_question


class ManualHandoverTests(unittest.TestCase):
    def setUp(self):
        # Unit tests must not depend on the running desktop guard's status.
        isolated_guard=patch('fault_guard.read',return_value={'state':'idle','active':None})
        isolated_guard.start()
        self.addCleanup(isolated_guard.stop)

    def test_requires_changed_complete_and_stable_question(self):
        old=(('prompt','123456'),('run','99'))
        new=(('prompt','654321'),('run','99'))
        verify_manual_next_question(old,new,new)
        for first,second in ((old,old),(new,old),((),new),((('run','99'),),new)):
            with self.assertRaises(RuntimeError):verify_manual_next_question(old,first,second)

    def app(self):
        app=object.__new__(IntegratedApp)
        record=Mock(data={'question_marker':(('prompt','123456'),)})
        app.audio_workflow=SimpleNamespace(comparison_record=record,analysis_started_at=None)
        app.status=Mock();app.root=Mock();app.stop=Mock();app.run_integrated=Mock()
        app.manual_takeover=Mock(return_value={'state':'manual'})
        app.task_future=Mock();app.task_future.done.return_value=False
        app.timer_restart_allowed=Mock(return_value=True)
        return app

    def test_user_report_is_preserved_and_does_not_claim_submission(self):
        app=self.app();record=app.audio_workflow.comparison_record
        app.manual_complete_and_continue();app.manual_complete_and_continue()
        app.manual_takeover.assert_called_once()
        self.assertFalse(record.update.call_args.kwargs['manual_handover']['submission_confirmed'])
        app.finish_manual_handover();app.run_integrated.assert_not_called()
        app.task_future.done.return_value=True
        app.finish_manual_handover()
        app.run_integrated.assert_called_once()
        self.assertIsNone(app.audio_workflow)
        self.assertEqual(dict(app.required_previous_marker)['prompt'],'123456')

    def test_unconfirmed_timer_blocks_handover_without_losing_old_record(self):
        app=self.app();old=app.audio_workflow
        app.manual_complete_and_continue();app.task_future.done.return_value=True
        app.timer_restart_allowed.return_value=False
        app.finish_manual_handover()
        app.run_integrated.assert_not_called();self.assertIs(app.audio_workflow,old)
        self.assertFalse(app.manual_handover_pending)

    def test_cancelled_handover_never_restarts_from_queued_callback(self):
        app=self.app();app.manual_complete_and_continue()
        app.manual_handover_pending=False;app.task_future.done.return_value=True
        app.finish_manual_handover();app.run_integrated.assert_not_called()

    def test_continue_waits_for_guard_to_release_old_run(self):
        app=self.app();app.manual_complete_and_continue();app.task_future.done.return_value=True
        with patch('fault_guard.read',return_value={'state':'armed','active':{'run_id':'old-run'}}):
            app.finish_manual_handover()
        app.run_integrated.assert_not_called();self.assertTrue(app.manual_handover_pending)
        with patch('fault_guard.read',return_value={'state':'idle','active':None}):app.finish_manual_handover()
        app.run_integrated.assert_called_once()
