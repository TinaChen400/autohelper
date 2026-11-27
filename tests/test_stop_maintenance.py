import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock,patch

import test_stop_dashboard as dashboard
from audio_lab.durable_io import write_json
from continuous_runner import ContinuousRunner
from fault_guard import GUARD_BUILD,GUARD_PROTOCOL,guard_compatibility,restart_idle_guard
from integrated_app import IntegratedApp
from timer_handover import begin_stop,finish_stop,paths,recover_interrupted,request_takeover,state,takeover_message

ROOT=Path(__file__).resolve().parents[1]


class StopMaintenanceTests(unittest.TestCase):
    def folder(self):
        temp=tempfile.TemporaryDirectory(dir=ROOT/'artifacts');self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def app(self,root):
        helper=dashboard.StopTests();self.addCleanup(helper.doCleanups)
        app=helper.app(root);app.guard_run_id='run1';app.write_runtime_status=Mock()
        app.escape_hotkey=Mock();return app

    def test_close_after_manual_takeover_never_queues_timer_stop(self):
        root=self.folder();app=self.app(root);request_takeover(root,'run1')
        app.manual_takeover_run='run1'
        with patch('dynamic_app.DynamicApp.close') as close,patch('fault_guard.ensure_guard') as launch:
            app.close()
        close.assert_called_once();launch.assert_not_called()
        self.assertEqual(app.guard_run_id,'run1')
        self.assertFalse((root/'artifacts/timer_check_request.json').exists())
        self.assertFalse((root/'artifacts/timer_stop_status.json').exists())
        self.assertTrue(app.cancel.is_set())

    def test_repeated_stop_preserves_success_and_sends_no_second_request(self):
        root=self.folder();app=self.app(root)
        begin_stop(root,'run1');finish_stop(root,'run1',{'confirmed':True,'reason':'网站确认'})
        path=root/'artifacts/timer_stop_status.json'
        write_json(path,{'run_id':'run1','state':'confirmed','confirmed':True})
        original=path.read_bytes()
        app.stop();app.stop()
        self.assertEqual(path.read_bytes(),original)
        self.assertFalse((root/'artifacts/timer_check_request.json').exists())
        self.assertIn('已确认停止',app.status.set.call_args.args[0])

    def test_repeated_pending_stop_keeps_same_request_and_covers_unarmed_guard(self):
        root=self.folder();app=self.app(root)
        app.stop()
        path=root/'artifacts/timer_check_request.json';original=path.read_bytes()
        app.stop()
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(json.loads(original)['run_id'],'run1')
        self.assertIn('尚未开始',app.status.set.call_args.args[0])

    def test_version_mismatch_blocks_start_before_activation_or_state_reset(self):
        root=self.folder();(root/'artifacts/fault_guard').mkdir(parents=True)
        write_json(root/'artifacts/fault_guard/status.json',{'state':'idle','build':'older'})
        app=object.__new__(IntegratedApp);app.guard_run_id='run1';app.status=Mock();app.activate=Mock()
        with patch('integrated_app.ROOT',root):app.run_integrated()
        app.activate.assert_not_called();self.assertEqual(app.guard_run_id,'run1')
        self.assertIn('版本',app.status.set.call_args.args[0])
        # Starting requires a compatible guardian; cancellation must remain
        # possible when that guardian is stale or has crashed.
        app.stop=Mock();app.root=Mock()
        with patch('integrated_app.ROOT',root),patch('compact_ui.show_health_alert'):
            result=app.manual_takeover()
        self.assertEqual(result['state'],'manual')
        self.assertTrue((root/'artifacts/timer_handover').exists())

    def test_matching_build_requires_fresh_heartbeat_and_pinned_process(self):
        root=self.folder();(root/'artifacts/fault_guard').mkdir(parents=True)
        path=root/'artifacts/fault_guard/status.json'
        status={'protocol':GUARD_PROTOCOL,'build':GUARD_BUILD,'pid':123,'process_created':'created','heartbeat_epoch':1000}
        write_json(path,status);process=Mock();process.state.return_value='alive'
        self.assertTrue(guard_compatibility(root,1001,lambda _:process)[0])
        self.assertFalse(guard_compatibility(root,1004,lambda _:process)[0])
        process.state.return_value='gone'
        self.assertFalse(guard_compatibility(root,1001,lambda _:process)[0])

    def test_guard_update_refuses_active_work_or_unidentified_legacy_owner(self):
        root=self.folder();(root/'artifacts/fault_guard').mkdir(parents=True)
        path=root/'artifacts/fault_guard/status.json';launch=Mock();process_ref=Mock()
        for status in ({'state':'handling'},{'state':'idle'}):
            write_json(path,status)
            with self.assertRaises(RuntimeError):restart_idle_guard(root,process_ref,launch)
        launch.assert_not_called();process_ref.assert_not_called()

    def test_idle_guard_update_replaces_only_pinned_owner(self):
        root=self.folder();(root/'artifacts/fault_guard').mkdir(parents=True)
        write_json(root/'artifacts/fault_guard/status.json',{'state':'idle','pid':123,'process_created':'created'})
        process=Mock();process.state.side_effect=['alive','gone','gone'];launch=Mock()
        restart_idle_guard(root,lambda _:process,launch)
        process.terminate.assert_called_once();process.close.assert_called_once();launch.assert_called_once_with(root)

    def test_real_dead_claim_owner_becomes_unknown_without_remote_retry(self):
        root=self.folder()
        child=subprocess.run([sys.executable,'-c',"import sys; from timer_handover import begin_stop; begin_stop(sys.argv[1],'run1')",str(root)],cwd=ROOT,capture_output=True,text=True,timeout=5)
        self.assertEqual(child.returncode,0,child.stderr)
        write_json(root/'artifacts/timer_stop_status.json',{'run_id':'run1','state':'stopping','confirmed':False})
        result=recover_interrupted(root,'run1')
        self.assertEqual(result['state'],'failed');self.assertTrue(result['interrupted'])
        self.assertFalse(begin_stop(root,'run1'))
        self.assertEqual(json.loads((root/'artifacts/timer_stop_status.json').read_text(encoding='utf-8'))['state'],'failed')

    def test_partial_claim_expires_instead_of_busy_forever(self):
        root=self.folder();path,_=paths(root,'run1');path.write_text('')
        now=path.stat().st_mtime
        with patch('timer_handover.time.time',return_value=now+1):self.assertEqual(state(root,'run1')['state'],'busy')
        from fault_policy import TIMER_CLAIM_SECONDS
        with patch('timer_handover.time.time',return_value=now+TIMER_CLAIM_SECONDS+1):self.assertEqual(state(root,'run1')['state'],'failed')

    def test_factory_failure_has_two_retries_without_creating_a_workflow(self):
        event=threading.Event();factory=Mock(side_effect=RuntimeError('OCR init failure'))
        runner=ContinuousRunner(event,Mock(),factory,lambda:True,lambda:False);runner.wait=Mock(return_value=True)
        runner.run()
        self.assertEqual(factory.call_count,3);self.assertEqual(runner.wait.call_count,2)
        self.assertTrue(event.is_set())

    def test_timing_message_separates_cleanup_remote_wait_and_termination(self):
        self.assertIn('8秒',takeover_message({'state':'pending'}))
        message=takeover_message({'state':'stopping','started_epoch':1})
        from fault_policy import TIMER_PROCESS_SECONDS
        self.assertIn(f'{TIMER_PROCESS_SECONDS}秒',message);self.assertIn('6秒',message);self.assertIn('已等待',message)


if __name__=='__main__':unittest.main()
