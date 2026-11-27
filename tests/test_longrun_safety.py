import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace

from audio_lab.durable_io import write_json
from audio_lab import pipeline,stage_cache
from continuous_runner import ContinuousRunner
from fault_guard import Guardian,fault_reason
from model_process import wait_for_model
from recovery_policy import OCRUnavailable,ModelRecoveryNeeded,RecoveryBudget,category
from stop_requests import queue_stop,pending,resolve
from timer_handover import request_takeover
from worker_watch import WorkerWatch,pulse,bounded_wait,stalled

ROOT=Path(__file__).resolve().parents[1]


class LongRunSafetyTests(unittest.TestCase):
    def folder(self):
        temp=tempfile.TemporaryDirectory(dir=ROOT/'artifacts');self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_five_hours_of_real_owner_checkpoints_have_no_total_runtime_limit(self):
        now=[1000];watch=WorkerWatch('run',lambda:now[0])
        with watch.bind():
            for _ in range(1800):
                now[0]+=10;pulse('question_observation')
                status={'run_id':'run','heartbeat_epoch':now[0],'running':True,'answer_worker':watch.snapshot()}
                self.assertIsNone(fault_reason(status,now[0]))

    def test_ui_heartbeat_and_observer_thread_cannot_hide_answer_deadlock(self):
        now=[1000];watch=WorkerWatch('run',lambda:now[0])
        with watch.bind():
            now[0]+=61
            thread=threading.Thread(target=lambda:watch.pulse('observer_is_alive'))
            thread.start();thread.join()
            status={'run_id':'run','heartbeat_epoch':now[0],'running':True,'answer_worker':watch.snapshot()}
            self.assertIn('答题线程',fault_reason(status,now[0]))

    def test_explicit_wait_deadline_is_not_extended_by_pulses(self):
        now=[1000];watch=WorkerWatch('run',lambda:now[0])
        with watch.bind(),bounded_wait('long_bounded_review',170):
            now[0]+=100;pulse('still_waiting')
            self.assertFalse(stalled(watch.snapshot(),'run',now[0]))
            with bounded_wait('nested',1000):
                now[0]+=71;pulse('cannot_extend_deadline')
                self.assertTrue(stalled(watch.snapshot(),'run',now[0]))

    def test_thread_stall_cancels_then_terminates_before_mock_timer_input(self):
        root=self.folder();now=[1000];order=[]
        process=Mock();process.state.return_value='alive'
        def terminate():order.append('terminate');process.state.return_value='gone'
        process.terminate.side_effect=terminate
        timer=Mock(side_effect=lambda *args:order.append('timer') or {'confirmed':True})
        guard=Guardian(root,timer,lambda _:process,lambda:now[0],lambda delay:now.__setitem__(0,now[0]+delay))
        status={'run_id':'run','pid':123,'process_created':'birth','running':True,'heartbeat_epoch':1000,
                'target_hwnd':99,'answer_worker':{'run_id':'run','checkpoint_epoch':1000,'finished':False,'deadline_epoch':None}}
        guard.tick(status);now[0]=1061;status['heartbeat_epoch']=1061;guard.tick(status)
        self.assertEqual(order,['terminate','timer']);timer.assert_called_once()
        incident=json.loads(Path(guard.state['last_incident']).read_text(encoding='utf-8'))
        self.assertIn('答题线程',incident['reason'])

    def test_component_budget_cannot_be_reset_by_changing_error_type(self):
        budget=RecoveryBudget(2)
        self.assertTrue(budget.consume(category(OCRUnavailable('ocr'))))
        self.assertTrue(budget.consume(category(ModelRecoveryNeeded('model'))))
        self.assertFalse(budget.consume(category(RuntimeError('page'))))

    def test_typed_model_failure_dispatches_model_recovery_without_discarding_capture(self):
        event=threading.Event()
        flow=SimpleNamespace(finished=threading.Event(),remote_submitted=False,round_captured=True,
            run=Mock(side_effect=ModelRecoveryNeeded('quality missing')),prepare_component_recovery=Mock(),
            recover_current_question=Mock(side_effect=lambda:event.set() or True),log=Mock(),
            stop_recovery_observers=Mock(),stop_audio=Mock())
        runner=ContinuousRunner(event,Mock(),lambda:flow,lambda:True,lambda:False);runner.wait=Mock(return_value=True)
        runner.run();flow.prepare_component_recovery.assert_called_once_with('model')
        self.assertTrue(flow.round_captured);flow.recover_current_question.assert_called_once()

    def test_model_deadline_kills_owned_pipeline_and_preserves_inputs(self):
        now=[0];event=Mock();event.is_set.return_value=False
        event.wait.side_effect=lambda _:now.__setitem__(0,now[0]+1)
        process=Mock();process.poll.return_value=None
        with patch('model_process.stop_owned_tree') as stop:
            with self.assertRaisesRegex(RuntimeError,'硬期限'):wait_for_model(process,event,2,lambda:now[0])
        stop.assert_called_once_with(process)

    def test_two_stop_requests_survive_global_status_overwrite_and_are_idempotent(self):
        root=self.folder();a=queue_stop(root,'a',99,'old');b=queue_stop(root,'b',99,'new')
        queue_stop(root,'a',100,'duplicate')
        write_json(root/'artifacts/timer_stop_status.json',{'run_id':'b','state':'pending'})
        self.assertEqual({request['run_id'] for _,request in pending(root)},{'a','b'})
        self.assertEqual(json.loads(a.read_text())['hwnd'],99)
        resolve(a,{'confirmed':False});self.assertEqual([request['run_id'] for _,request in pending(root)],['b'])

    def test_stale_running_status_of_dead_owner_does_not_block_durable_timer_stop(self):
        root=self.folder();(root/'artifacts').mkdir()
        write_json(root/'artifacts/assistant_runtime_status.json',{'running':True,'pid':123,'process_created':'old'})
        process=Mock();process.state.return_value='gone';timer=Mock(return_value={'confirmed':True})
        guard=Guardian(root,timer,lambda _:process)
        request={'id':'run','run_id':'run','hwnd':99}
        self.assertTrue(guard.check_request(request)['confirmed'])
        self.assertTrue(guard.check_request(request)['confirmed']);timer.assert_called_once()

    def test_live_answer_owner_blocks_independent_timer_input(self):
        root=self.folder();(root/'artifacts').mkdir()
        write_json(root/'artifacts/assistant_runtime_status.json',{'running':True,'pid':123,'process_created':'live'})
        process=Mock();process.state.return_value='alive';timer=Mock()
        guard=Guardian(root,timer,lambda _:process)
        self.assertIsNone(guard.check_request({'id':'run','run_id':'run','hwnd':99}));timer.assert_not_called()

    def test_manual_cancel_still_blocks_queued_timer_request(self):
        root=self.folder();timer=Mock();request_takeover(root,'run')
        guard=Guardian(root,timer)
        self.assertEqual(guard.check_request({'id':'run','run_id':'run','hwnd':99})['state'],'manual')
        timer.assert_not_called()

    def test_failed_notification_does_not_prevent_authorized_timer_stop(self):
        root=self.folder();timer=Mock(return_value={'confirmed':True});guard=Guardian(root,timer)
        guard.alarm=Mock()
        with patch('phone_notify.enqueue',side_effect=OSError('disk fault')):
            result=guard.check_request({'id':'run','run_id':'run','hwnd':99})
        self.assertTrue(result['confirmed']);timer.assert_called_once();guard.alarm.assert_called()

    def test_pipeline_retry_reuses_successful_stages_only_for_identical_inputs(self):
        root=self.folder();(root/'A.wav').write_bytes(b'audio A');(root/'B.wav').write_bytes(b'audio B')
        calls=[];fail_quality=[True]
        def child(folder,command,timeout,**kwargs):
            stage=command[command.index('--stage')+1] if '--stage' in command else 'naturalness'
            calls.append(stage)
            if stage=='quality' and fail_quality[0]:return SimpleNamespace(returncode=1)
            values={'asr':{'transcripts':{'A':'a','B':'b'}},'quality':{'quality':{}},'naturalness':{'scores':{}}}
            stage_cache.output_path(folder,stage).write_text(json.dumps({**values[stage],'timings':{},'models':{}}))
            return SimpleNamespace(returncode=0)
        with patch('audio_lab.segment_session.segment',return_value={'task_type':'ab_only'}), \
                patch.object(pipeline,'run_cancellable',side_effect=child), \
                patch('audio_lab.decision_engine.build_decisions',return_value={'judgments':{'pronunciation':{'judgment':'Both Good'}}}):
            with patch.object(sys,'argv',['pipeline',str(root)]):pipeline.main()
            self.assertEqual(set(calls),{'asr','quality','naturalness'})
            calls.clear();fail_quality[0]=False
            with patch.object(sys,'argv',['pipeline',str(root),'--retry-failed']):pipeline.main()
            self.assertEqual(calls,['quality'])
        key=stage_cache.input_key(root)
        self.assertTrue(stage_cache.reusable(root,'asr',pipeline.ROOT/'evaluate_clips.py',key))
        (root/'asr_report.json').write_text('{}')
        self.assertFalse(stage_cache.reusable(root,'asr',pipeline.ROOT/'evaluate_clips.py',key))
        (root/'B.wav').write_bytes(b'different question')
        self.assertFalse(stage_cache.reusable(root,'quality',pipeline.ROOT/'evaluate_clips.py',stage_cache.input_key(root)))

    def test_success_exit_without_stage_result_is_a_model_fault(self):
        root=self.folder()
        with patch.object(pipeline,'run_cancellable',return_value=SimpleNamespace(returncode=0)):
            elapsed,error=pipeline.run_stage(root,'asr','evaluate_clips.py',[])
        self.assertIn('未生成有效',error)

    def test_rescue_and_main_guard_share_one_stop_permission(self):
        from fault_guard import rescue
        root=self.folder();queue_stop(root,'run',99,'lost guardian')
        timer=Mock(return_value={'confirmed':True});process=Mock();process.state.return_value='gone'
        with patch('phone_notify.delivery_worker'),patch('fault_guard.ensure_guard') as restart:
            rescue('run',root,lambda _:process,timer)
        restart.assert_called_once_with(root)
        guard=Guardian(root,timer,lambda _:process)
        guard.handle({'run_id':'run','pid':123,'process_created':'birth'},'late main guardian')
        timer.assert_called_once();self.assertEqual(list(pending(root)),[])
        result=json.loads((root/'artifacts/timer_stop_status.json').read_text(encoding='utf-8'))
        self.assertTrue(result['confirmed'])

    def test_late_guard_does_not_overwrite_another_owners_confirmed_result(self):
        from timer_handover import begin_stop,finish_stop
        root=self.folder();process=Mock();process.state.return_value='gone';timer=Mock()
        guard=Guardian(root,timer,lambda _:process)
        def another_owner(*args):
            begin_stop(root,'run');finish_stop(root,'run',{'confirmed':True,'reason':'rescue confirmed'})
            return False
        with patch('timer_handover.begin_stop',side_effect=another_owner):
            guard.handle({'run_id':'run','pid':123,'process_created':'birth'},'main fault')
        timer.assert_not_called()
        self.assertTrue(json.loads((root/'artifacts/timer_stop_status.json').read_text(encoding='utf-8'))['confirmed'])

    def test_corrupt_old_outbox_receipt_does_not_block_new_alert(self):
        from phone_notify import enqueue,deliver_pending
        root=self.folder();enqueue('current alert','z_new',root)
        (root/'artifacts/notification_outbox/a_bad.json').write_text('{broken')
        send=Mock(return_value={'message_id':1})
        with patch('phone_notify.settings',return_value={'enabled':True,'token_dpapi':'fake','chat_id':'fake'}),patch('phone_notify.crypt_token',return_value='fake'):
            deliver_pending(root,send=send)
        send.assert_called_once()

    def test_takeover_cancels_all_durable_old_stop_intents(self):
        from integrated_app import IntegratedApp
        from timer_handover import begin_stop
        root=self.folder();queue_stop(root,'older-run',99,'old error')
        app=object.__new__(IntegratedApp);app.guard_run_id='run';app.guard_ready=Mock(return_value=True)
        app.stop=Mock();app.status=Mock();app.root=Mock()
        with patch('integrated_app.ROOT',root),patch('compact_ui.show_health_alert'):
            result=app.manual_takeover()
        self.assertEqual(result['state'],'manual');self.assertFalse(begin_stop(root,'older-run'))

    def test_dead_guard_during_already_requested_stop_still_launches_rescue_once(self):
        from integrated_app import IntegratedApp
        root=self.folder();queue_stop(root,'run',99,'stop requested')
        app=object.__new__(IntegratedApp);app.guard_run_id='run';app.cancel=threading.Event();app.cancel.set()
        app.task_future=Mock();app.task_future.done.return_value=True;app.stop=Mock()
        with patch('integrated_app.ROOT',root),patch('fault_guard.monitor_lost',return_value=True),patch('fault_guard.launch_rescue') as launch:
            app.supervise_guard({'state':'handling','pid':123});app.supervise_guard({'state':'handling','pid':123})
        launch.assert_called_once_with(root,'run');app.stop.assert_not_called()

    def test_live_guard_doing_timer_work_is_not_misidentified_as_stalled(self):
        from fault_guard import monitor_lost
        process=Mock();process.state.return_value='alive'
        status={'state':'handling','pid':123,'process_created':'birth','heartbeat_epoch':1000}
        self.assertFalse(monitor_lost(status,1025,lambda _:process))
        process.state.return_value='gone'
        self.assertTrue(monitor_lost(status,1025,lambda _:process))

    def test_model_thread_deadline_catches_hang_even_when_answer_owner_keeps_pulsing(self):
        from fault_policy import MODEL_PROCESS_SECONDS
        now=1000+MODEL_PROCESS_SECONDS+31
        status={'run_id':'run','running':True,'heartbeat_epoch':now,'analysis_active':True,'analysis_started_epoch':1000,
            'answer_worker':{'run_id':'run','checkpoint_epoch':now,'deadline_epoch':None,'finished':False}}
        self.assertIn('后台模型',fault_reason(status,now))

    def test_unknown_previous_stop_is_alerted_without_blind_retry(self):
        from timer_handover import begin_stop,finish_stop
        root=self.folder();begin_stop(root,'run');finish_stop(root,'run',{'confirmed':False,'reason':'owner lost'})
        timer=Mock();guard=Guardian(root,timer)
        result=guard.check_request({'id':'run','run_id':'run','hwnd':99})
        self.assertEqual(result['state'],'failed');timer.assert_not_called()
        receipt=json.loads((root/'artifacts/notification_outbox/check_result_run.json').read_text(encoding='utf-8'))
        self.assertIn('未知',receipt['text'])


if __name__=='__main__':unittest.main()
