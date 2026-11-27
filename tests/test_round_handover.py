import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

from audio_lab.durable_io import write_json
from integrated_app import IntegratedApp
from round_handover import fence_previous_rounds
from stop_requests import queue_stop
from timer_handover import begin_stop,finish_stop,paths,state


class ConfirmedRoundTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        (self.root/'artifacts/timer_sentinel/hidden').mkdir(parents=True)

    def test_old_warning_and_unpublished_arm_are_fenced_without_erasing_history(self):
        timer=self.root/'artifacts/timer_stop_status.json'
        write_json(timer,{'run_id':'old','state':'failed','confirmed':False})
        original=timer.read_bytes()
        write_json(self.root/'artifacts/timer_sentinel/hidden/arm.json',{'run_id':'hidden'})
        queue_stop(self.root,'queued',123,'old error')
        ready,runs=fence_previous_rounds(self.root)
        self.assertTrue(ready)
        for run in ('old','hidden','queued'):
            self.assertEqual(state(self.root,run)['state'],'manual')
            self.assertFalse(begin_stop(self.root,run))
        self.assertEqual(original,timer.read_bytes())

    def test_stop_winner_blocks_new_round(self):
        begin_stop(self.root,'old')
        self.assertFalse(fence_previous_rounds(self.root,['old'])[0])

    def test_completed_failure_does_not_block_explicit_handoff(self):
        begin_stop(self.root,'old');finish_stop(self.root,'old',{'confirmed':False})
        self.assertTrue(fence_previous_rounds(self.root,['old'])[0])

    def test_expired_owner_still_alive_or_unknown_blocks(self):
        begin_stop(self.root,'old')
        claim,_=paths(self.root,'old')
        write_json(claim,{'owner':'stopping','pid':1,'process_created':1,'deadline_epoch':0})
        for identity in ('alive','unknown','gone'):
            with self.subTest(identity=identity),patch('fault_guard.ProcessRef') as ref:
                ref.return_value.state.return_value=identity
                self.assertEqual(fence_previous_rounds(self.root,['old'])[0],identity=='gone')

    def app(self):
        app=object.__new__(IntegratedApp)
        app.guard_ready=Mock(return_value=True);app.status=Mock();app.root=Mock()
        app.refresh_guard_for_start=Mock()
        app.guard_run_id='old';app.audio_workflow=None;app.task_future=None
        app.stop_tasking_follow=Mock();app._run_integrated_now=Mock()
        app.follow_tasking=Mock();app.follow_tasking.get.return_value=True
        return app

    def test_explicit_entry_bypasses_preparation_and_scopes_exemption(self):
        app=self.app()
        def start():
            self.assertTrue(app.confirmed_round_start)
            self.assertTrue(app.timer_restart_allowed())
        app._run_integrated_now.side_effect=start
        with patch('integrated_app.ROOT',self.root):app.confirmed_start()
        app._run_integrated_now.assert_called_once()
        self.assertFalse(app.confirmed_round_start)
        app.root.after.assert_not_called()

    def test_active_worker_or_bad_guard_cannot_be_bypassed(self):
        app=self.app();app.task_future=Mock();app.task_future.done.return_value=False
        with patch('integrated_app.ROOT',self.root):app.confirmed_start()
        app._run_integrated_now.assert_not_called()
        app.task_future=None;app.guard_ready.return_value=False
        app.confirmed_start();app._run_integrated_now.assert_not_called()

    def test_exemption_clears_even_on_failure(self):
        app=self.app();app._run_integrated_now.side_effect=RuntimeError('test')
        with patch('integrated_app.ROOT',self.root),self.assertRaises(RuntimeError):app.confirmed_start()
        self.assertFalse(app.confirmed_round_start)

    def test_conversation_route_runs_after_guard_and_historical_stop_fence(self):
        app=self.app()
        write_json(self.root/'artifacts/timer_stop_status.json',{'run_id':'old','state':'failed','confirmed':False})
        def route(owner):
            self.assertTrue(owner.confirmed_round_start)
            self.assertIn('old',owner.acknowledged_timer_runs)
            return True
        with patch('integrated_app.ROOT',self.root),patch('task_modes.route_selected_mode',side_effect=route) as routing:
            app.confirmed_start()
        routing.assert_called_once_with(app)
        app._run_integrated_now.assert_not_called()
        self.assertFalse(app.confirmed_round_start)

    def test_conversation_route_cannot_skip_guard_refresh(self):
        app=self.app();app.guard_ready.return_value=False;app.refresh_guard_for_start=Mock()
        with patch('task_modes.route_selected_mode') as routing:app.confirmed_start()
        routing.assert_not_called();app.refresh_guard_for_start.assert_called_once()

    def test_saved_resume_refreshes_guard_then_retries_the_same_folder(self):
        app=self.app();app.guard_ready.return_value=False
        app.confirmed_resume('saved-question')
        callback=app.refresh_guard_for_start.call_args.kwargs['on_ready']
        with patch.object(app,'confirmed_resume') as resumed:callback()
        resumed.assert_called_once_with('saved-question')

    def test_conversation_route_cannot_skip_inflight_timer_stop(self):
        app=self.app();begin_stop(self.root,'old')
        with patch('integrated_app.ROOT',self.root),patch('task_modes.route_selected_mode') as routing:
            app.confirmed_start()
        routing.assert_not_called()
