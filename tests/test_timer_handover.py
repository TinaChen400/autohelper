import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock,patch

from fault_guard import Guardian
from timer_handover import begin_stop,finish_stop,request_takeover,state,takeover_message,combined_state

ROOT=Path(__file__).resolve().parents[1]


class TimerHandoverTests(unittest.TestCase):
    def folder(self):
        temporary=tempfile.TemporaryDirectory(dir=ROOT/'artifacts')
        self.addCleanup(temporary.cleanup)
        return Path(temporary.name)

    def status(self):
        return {'run_id':'run1','pid':123,'process_created':'created','running':True,
                'heartbeat_epoch':1000,'target_hwnd':456,'progress':{}}

    def test_manual_winner_blocks_old_stop_after_restart(self):
        root=self.folder()
        self.assertEqual(request_takeover(root,'run1')['state'],'manual')
        for _ in range(3):self.assertFalse(begin_stop(root,'run1'))
        timer=Mock();process=Mock()
        guard=Guardian(root,timer,lambda _:process)
        guard.handle(self.status(),'旧故障')
        timer.assert_not_called();process.assert_not_called()
        self.assertTrue(begin_stop(root,'new-run'))

    def test_stop_winner_reports_in_progress_then_success_and_recovery(self):
        root=self.folder();self.assertTrue(begin_stop(root,'run1'))
        self.assertEqual(request_takeover(root,'run1')['state'],'stopping')
        self.assertIn('不能再取消',takeover_message(state(root,'run1')))
        finish_stop(root,'run1',{'confirmed':True,'reason':'网站已确认'})
        result=request_takeover(root,'run1')
        self.assertEqual(result['state'],'confirmed')
        self.assertIn('Continue Tasking',takeover_message(result))
        self.assertIn('Start Timer',takeover_message(result))
        self.assertFalse(begin_stop(root,'run1'))

    def test_failure_never_claims_timer_is_running_or_stopped(self):
        root=self.folder();begin_stop(root,'run1')
        finish_stop(root,'run1',{'confirmed':False,'reason':'timeout'})
        result=request_takeover(root,'run1')
        self.assertEqual(result['state'],'failed')
        self.assertIn('未确认',takeover_message(result))

    def test_takeover_during_guard_cleanup_cancels_stop_and_termination(self):
        root=self.folder();process=Mock();process.state.return_value='alive'
        timer=Mock();now=[1000]
        def sleep(seconds):
            now[0]+=seconds
            request_takeover(root,'run1')
        guard=Guardian(root,timer,lambda _:process,lambda:now[0],sleep)
        guard.handle(self.status(),'故障')
        timer.assert_not_called();process.terminate.assert_not_called()
        result=json.loads((root/'artifacts/timer_stop_status.json').read_text(encoding='utf-8'))
        self.assertEqual(result['state'],'cancelled')
        self.assertEqual(state(root,'run1')['state'],'manual')

    def test_takeover_after_dispatch_waits_for_real_result_and_does_not_dispatch_twice(self):
        root=self.folder();process=Mock();process.state.return_value='gone'
        entered=threading.Event();release=threading.Event()
        def stop(*args):
            entered.set();release.wait(3)
            return {'confirmed':True,'reason':'网站已确认'}
        timer=Mock(side_effect=stop)
        guard=Guardian(root,timer,lambda _:process)
        thread=threading.Thread(target=guard.handle,args=(self.status(),'故障'))
        thread.start()
        try:
            self.assertTrue(entered.wait(2))
            self.assertEqual(request_takeover(root,'run1')['state'],'stopping')
            self.assertEqual(json.loads((root/'artifacts/timer_stop_status.json').read_text(encoding='utf-8'))['state'],'stopping')
        finally:release.set();thread.join(3)
        self.assertFalse(thread.is_alive());timer.assert_called_once()
        self.assertEqual(state(root,'run1')['state'],'confirmed')

    def test_two_real_processes_cannot_both_win(self):
        root=self.folder()
        code="import sys; from timer_handover import claim; print(int(claim(sys.argv[1],sys.argv[2],sys.argv[3])))"
        for index in range(8):
            run='race-'+str(index)
            children=[subprocess.Popen([sys.executable,'-c',code,str(root),run,owner],
                cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                for owner in ('manual','stopping')]
            outputs=[child.communicate(timeout=5) for child in children]
            self.assertTrue(all(child.returncode==0 for child in children),outputs)
            self.assertEqual(sum(int(out.strip()) for out,err in outputs),1)
            winner=next(owner for owner,(out,err) in zip(('manual','stopping'),outputs) if int(out.strip())==1)
            # A stop-owning child has deliberately exited here. Lifecycle
            # checking may already mark its result unknown; it must not grant
            # manual ownership or allow a second stop claim.
            self.assertIn(state(root,run)['state'],('manual',) if winner=='manual' else ('stopping','failed'))
            self.assertFalse(begin_stop(root,run))

    def test_pending_notification_is_cancelled_after_takeover(self):
        from phone_notify import enqueue,deliver_pending
        root=self.folder()
        enqueue('旧停止通知',key='old',root=root,cancel_on_manual_run='run1')
        request_takeover(root,'run1');send=Mock()
        with patch('phone_notify.settings',return_value={'enabled':True,'token_dpapi':'fake','chat_id':'fake'}),patch('phone_notify.crypt_token',return_value='fake'):
            deliver_pending(root,send=send)
        send.assert_not_called()
        self.assertEqual(json.loads((root/'artifacts/notification_outbox/old.json').read_text(encoding='utf-8'))['state'],'cancelled')

    def test_ui_takeover_cancels_also_an_older_queued_check(self):
        from integrated_app import IntegratedApp
        from audio_lab.durable_io import write_json
        root=self.folder();(root/'artifacts/fault_guard').mkdir(parents=True)
        write_json(root/'artifacts/timer_check_request.json',{'id':'older-check','run_id':'old-run'})
        write_json(root/'artifacts/fault_guard/watch.json',{})
        app=object.__new__(IntegratedApp);app.guard_run_id='run1'
        app.stop=Mock();app.status=Mock();app.root=Mock()
        app.guard_ready=Mock(return_value=True)
        with patch('integrated_app.ROOT',root),patch('compact_ui.show_health_alert'):
            result=app.manual_takeover()
        self.assertEqual(result['state'],'manual')
        app.stop.assert_called_once_with(reason='用户人工接管，取消答题操作',keep_timer=True)
        self.assertFalse(begin_stop(root,'run1'));self.assertFalse(begin_stop(root,'old-run'))

    def test_acknowledged_finished_old_failure_does_not_poison_current_takeover(self):
        from integrated_app import IntegratedApp
        from audio_lab.durable_io import write_json
        root=self.folder();(root/'artifacts/fault_guard').mkdir(parents=True)
        begin_stop(root,'old-run');finish_stop(root,'old-run',{'confirmed':False})
        write_json(root/'artifacts/timer_check_request.json',{'id':'old-check','run_id':'old-run'})
        app=object.__new__(IntegratedApp);app.guard_run_id='current'
        app.acknowledged_timer_runs={'old-run'}
        app.stop=Mock();app.status=Mock();app.root=Mock()
        with patch('integrated_app.ROOT',root),patch('compact_ui.show_health_alert'):
            result=app.manual_takeover()
        self.assertEqual(result['state'],'manual')
        self.assertNotIn('old-run',app.manual_takeover_runs)
        self.assertEqual(state(root,'old-run')['state'],'failed')

    def test_any_already_started_old_operation_blocks_restart(self):
        from integrated_app import IntegratedApp
        root=self.folder();request_takeover(root,'new-run');begin_stop(root,'old-run')
        app=object.__new__(IntegratedApp);app.guard_run_id='new-run';app.status=Mock()
        app.manual_takeover_run='new-run';app.manual_takeover_runs=['old-run','new-run']
        with patch('integrated_app.ROOT',root):self.assertFalse(app.timer_restart_allowed())
        self.assertIn('已经开始',app.status.set.call_args.args[0])
        self.assertEqual(combined_state(root,app.manual_takeover_runs)['state'],'stopping')


if __name__=='__main__':unittest.main()
