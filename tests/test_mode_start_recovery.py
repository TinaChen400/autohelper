import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from integrated_app import IntegratedApp
from task_modes import LEGACY,CONVERSATION


class ModeStartRecoveryTests(unittest.TestCase):
    def app(self):
        app=object.__new__(IntegratedApp)
        app.local_work_pending=Mock(return_value=False)
        app.status=Mock();app.root=Mock();app.generation=0
        app.confirmed_start=Mock()
        return app

    def test_changed_source_requests_reload_without_replacing_guard(self):
        app=self.app()
        with patch('fault_guard.source_build',return_value='new'),patch('fault_guard.GUARD_BUILD','old'),patch('integrated_app.threading.Thread') as thread:
            app.refresh_guard_for_start()
        thread.assert_not_called()
        self.assertIn('重新打开',app.status.set.call_args.args[0])

    def test_unresponsive_update_has_bounded_wait_and_never_starts(self):
        app=self.app()
        with patch('fault_guard.source_build',return_value='same'),patch('fault_guard.GUARD_BUILD','same'),patch('integrated_app.threading.Thread'),patch('integrated_app.time.monotonic',side_effect=[0,11]):
            app.refresh_guard_for_start()
            app.root.after.call_args.args[1]()
        self.assertFalse(app.guard_update_in_progress)
        self.assertIn('超时',app.status.set.call_args.args[0])
        app.confirmed_start.assert_not_called()

    def test_empty_background_queue_keeps_polling_without_callback_error(self):
        app=self.app()
        with patch('fault_guard.source_build',return_value='same'),patch('fault_guard.GUARD_BUILD','same'),patch('integrated_app.threading.Thread'),patch('integrated_app.time.monotonic',side_effect=[0,1]):
            app.refresh_guard_for_start()
            app.root.after.call_args.args[1]()
        self.assertTrue(app.guard_update_in_progress)
        self.assertEqual(app.root.after.call_count,2)
        app.confirmed_start.assert_not_called()

    def test_stop_cancels_pending_update_callback(self):
        app=self.app()
        with patch('fault_guard.source_build',return_value='same'),patch('fault_guard.GUARD_BUILD','same'),patch('integrated_app.threading.Thread'):
            app.refresh_guard_for_start()
            app.generation+=1
            app.root.after.call_args.args[1]()
        self.assertFalse(app.guard_update_in_progress)
        app.confirmed_start.assert_not_called()

    def test_both_modes_start_after_the_shared_fence(self):
        for mode in (LEGACY,CONVERSATION):
            with self.subTest(mode=mode):
                app=self.app();app.guard_ready=Mock(return_value=True)
                app.stop_tasking_follow=Mock();app._run_integrated_now=Mock()
                app.task_mode=SimpleNamespace(get=lambda:mode)
                with patch('round_handover.fence_previous_rounds',return_value=(True,['old'])),patch('conversation_auto.start_conversation') as conversation:
                    IntegratedApp.confirmed_start(app)
                self.assertFalse(app.confirmed_round_start)
                self.assertEqual(app.acknowledged_timer_runs,{'old'})
                self.assertEqual(conversation.call_count,int(mode==CONVERSATION))
                self.assertEqual(app._run_integrated_now.call_count,int(mode==LEGACY))
