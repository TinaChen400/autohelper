"""Startup and failure presentation without desktop input or native windows."""
import json,queue,tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from concurrent.futures import ThreadPoolExecutor
from conversation_startup import prepare_runtime
from audio_lab.runtime_health import RuntimeUnavailable
from compact_ui import show_conversation_startup,show_task_error
from conversation_auto import conversation_work
from dynamic_app import DynamicApp

class ConversationStartupRecoveryTests(unittest.TestCase):
    def test_gpu_only_never_falls_back_to_cpu(self):
        with patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('4551')), \
             patch('audio_lab.runtime_health.require_cpu_audio') as cpu:
            with self.assertRaises(RuntimeUnavailable):
                prepare_runtime('.',agent_assisted=True,automatic_votes=True,gpu_required=True)
        cpu.assert_not_called()
    def test_blocked_gpu_falls_back_only_to_the_existing_agent_cpu_route(self):
        with patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('WinError 4551')),\
             patch('audio_lab.runtime_health.require_cpu_audio',return_value={'runtime':'cpu-python'}) as cpu:
            result=prepare_runtime('.',agent_assisted=True)
        self.assertEqual(result['device'],'cpu');self.assertTrue(result['fallback'])
        self.assertIn('4551',result['gpu_error']);cpu.assert_called_once()

    def test_authorized_cpu_workflow_can_reach_criterion_specific_submission_checks(self):
        with patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('WinError 4551')),\
             patch('audio_lab.runtime_health.require_cpu_audio',return_value={'runtime':'cpu-python'}) as cpu:
            result=prepare_runtime('.',agent_assisted=True,automatic_votes=True)
        self.assertEqual(result['device'],'cpu')
        cpu.assert_called_once()
        # Runtime availability alone never grants submission permission.
        from conversation_form import automatic_submission_allowed,KEYS
        self.assertFalse(automatic_submission_allowed({'state':'uncertain'}, {},
            {'rows':[{'key':k} for k in KEYS],'rationale_required':True},allow_candidates=True))

    def test_both_failures_remain_visible_in_the_error(self):
        with patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('WinError 4551')),\
             patch('audio_lab.runtime_health.require_cpu_audio',side_effect=RuntimeUnavailable('CPU model missing')):
            with self.assertRaises(RuntimeUnavailable) as caught:prepare_runtime('.',agent_assisted=True)
        self.assertIn('4551',str(caught.exception));self.assertIn('CPU model missing',str(caught.exception))

    def test_available_gpu_is_used_without_starting_cpu(self):
        with patch('audio_lab.runtime_health.require_cuda',return_value={'runtime':'gpu-python'}),\
             patch('audio_lab.runtime_health.require_cpu_audio') as cpu:
            result=prepare_runtime('.',agent_assisted=True)
        self.assertEqual(result['device'],'cuda');self.assertFalse(result['fallback'])
        cpu.assert_not_called()

    def test_fallback_reaches_the_first_flow_without_starting_unused_ollama(self):
        from tests.test_conversation_continuous_mode import ContinuousModeTests
        helper=ContinuousModeTests();event=Mock();event.is_set.return_value=False;send=Mock()
        app=helper.app(event,send);app.conversation_auto_submit=False
        app.conversation_agent_assisted_submit=True
        flow=helper.flow(False)
        with patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('4551')),\
             patch('audio_lab.runtime_health.require_cpu_audio',return_value={'runtime':'cpu-python'}),\
             patch('audio_lab.local_service.ensure_service') as service,\
             patch('conversation_auto.ConversationAuto',return_value=flow) as factory:
            conversation_work(app,123)(event,send)
        self.assertTrue(flow.cpu_audio_review);self.assertTrue(flow.agent_assisted_submit)
        self.assertFalse(factory.call_args.kwargs['submit'])
        flow.run.assert_called_once();service.assert_not_called()
        self.assertEqual(send.call_args_list[0].args[0],'conversation_startup')

    def test_fallback_first_question_reaches_the_real_start_listening_control(self):
        from tests.test_conversation_start import StartTransitionTests
        from tests.test_conversation_continuous_mode import ContinuousModeTests
        frames=StartTransitionTests()
        flow=frames.flow([frames.frame(),frames.frame(),frames.frame(False,1,'pause')])
        def first_question():
            flow.ensure_listening_started()
            return False
        flow.run=first_question
        event=Mock();event.is_set.return_value=False
        app=ContinuousModeTests().app(event,Mock());app.conversation_auto_submit=False
        app.conversation_agent_assisted_submit=True
        with patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('4551')),\
             patch('audio_lab.runtime_health.require_cpu_audio',return_value={'runtime':'cpu-python'}),\
             patch('conversation_auto.ConversationAuto',return_value=flow):
            conversation_work(app,123)(event,Mock())
        self.assertTrue(flow.cpu_audio_review)
        flow.mouse.click_box.assert_called_once()

    def ui(self):
        names=('status','audio_status','top_result','model_duration','question_stage','question_duration',
               'result_context','human_status','conversation_summary')
        return SimpleNamespace(**{n:Mock() for n in names},audio_workflow=object(),conversation_table=Mock())

    def test_startup_clears_legacy_submit_counters_before_runtime_checks(self):
        app=self.ui();show_conversation_startup(app,{'state':'checking','sequence':1})
        self.assertIsNone(app.audio_workflow)
        self.assertEqual(app.conversation_sequence,1)
        app.question_stage.set.assert_called_with('连续第 1 题 · 检查音频运行环境')
        app.question_duration.set.assert_called_with('—')
        self.assertEqual(app.conversation_phase,'startup')

    def test_worker_failure_is_persisted_and_rendered_as_startup_failure(self):
        app=self.ui();app.cancel=threading.Event();app.generation=0
        app.messages=queue.Queue();app.detector=object();app.defer_detector_loading=True
        app.pool=ThreadPoolExecutor(max_workers=1)
        def broken(event,send):raise RuntimeUnavailable('WinError 4551; CPU model missing')
        broken.task_kind='conversation';broken.startup_complete=False
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp,patch('dynamic_app.ROOT',Path(tmp)):
            DynamicApp.start_task(app,broken);app.task_future.result(timeout=5)
            failures=[row for row in list(app.messages.queue) if row[1]=='task_error']
            self.assertEqual(len(failures),1)
            data=json.loads((Path(tmp)/'artifacts/task_failures.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(data['stage'],'startup');self.assertIn('4551',data['message'])
            show_task_error(app,failures[0][2])
            self.assertEqual(app.conversation_startup_state['state'],'failed')
            app.model_duration.set.assert_called_with('启动失败')
            self.assertIn('CPU model missing',app.status.set.call_args.args[0])
        app.pool.shutdown()

    def test_real_worker_startup_error_reaches_the_ui_without_legacy_state(self):
        app=self.ui();app.cancel=threading.Event();app.generation=0
        app.messages=queue.Queue();app.detector=Mock();app.activate=Mock()
        app.root=Mock();app.render=Mock();app.drain=Mock();app.pool=ThreadPoolExecutor(max_workers=1)
        app.conversation_agent_assisted_submit=True;app.conversation_auto_submit=False
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp,\
             patch('dynamic_app.ROOT',Path(tmp)),\
             patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('GPU WinError 4551')),\
             patch('audio_lab.runtime_health.require_cpu_audio',side_effect=RuntimeUnavailable('CPU missing')):
            DynamicApp.start_task(app,conversation_work(app,123))
            app.task_future.result(timeout=5)
            DynamicApp.drain(app)
        app.pool.shutdown()
        app.activate.assert_not_called();app.render.assert_not_called()
        self.assertIsNone(app.audio_workflow)
        self.assertEqual(app.conversation_phase,'startup_failed')
        app.model_duration.set.assert_called_with('启动失败')
        self.assertIn('CPU missing',app.status.set.call_args.args[0])
        self.assertNotIn('Timer',app.status.set.call_args.args[0])

    def test_dashboard_does_not_replace_failure_with_old_timer_status(self):
        from tests.test_stop_dashboard import StopTests
        from integrated_app import IntegratedApp
        helper=StopTests()
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            app=helper.app(Path(tmp))
            app.task_failure={'stage':'startup','message':'GPU 4551; CPU missing'}
            app.update_dashboard()
            self.assertIn('4551',app.status.set.call_args.args[0])
            self.assertNotIn('Timer',app.status.set.call_args.args[0])
        helper.doCleanups()

if __name__=='__main__':unittest.main()
