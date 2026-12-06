import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from v2_dashboard import configure_execution,PRODUCTION,TEST,short_status

class DashboardModeTests(unittest.TestCase):
    def app(self):
        return SimpleNamespace(task_future=None,local_work_pending=lambda:False,test_mode_var=Mock(),question_limit=None)

    def test_production_submits_and_continues_without_test_limit(self):
        app=self.app();configure_execution(app,TEST);configure_execution(app,PRODUCTION)
        self.assertTrue(app.conversation_auto_submit);self.assertFalse(app.conversation_test_before_submit)
        self.assertTrue(app.conversation_continuous);self.assertIsNone(app.question_limit)

    def test_test_mode_never_enables_submit(self):
        app=self.app();configure_execution(app,TEST)
        self.assertFalse(app.conversation_auto_submit);self.assertTrue(app.conversation_test_before_submit)
        self.assertFalse(app.conversation_continuous);self.assertEqual(app.question_limit,1)

    def test_active_or_paused_unfinished_worker_cannot_change_policy(self):
        app=self.app();app.task_future=Mock();app.task_future.done.return_value=False
        self.assertFalse(configure_execution(app,PRODUCTION));self.assertFalse(hasattr(app,'conversation_auto_submit'))

    def test_initial_explicit_question_limit_is_respected(self):
        app=self.app();app.question_limit=3;configure_execution(app,PRODUCTION,initial=True)
        self.assertEqual(app.question_limit,3)

    def test_timer_only_cli_flag_does_not_disable_submission(self):
        app=self.app()
        with patch('v2_dashboard.sys.argv',['launch_v2.py','--test-mode']):configure_execution(app,PRODUCTION,initial=True)
        self.assertTrue(app.conversation_auto_submit);app.test_mode_var.set.assert_not_called()

    def test_short_status_preserves_actual_failures(self):
        text=short_status('测试已暂停；录音和结果已保留。未切换 Outlier，未请求停止网页 Timer。')
        self.assertIn('已停止',text);self.assertNotIn('未提交',text)
        self.assertEqual(short_status('选项点击未响应'),'选项点击未响应')

    def test_production_worker_immediately_creates_next_question_after_confirmed_transition(self):
        from conversation_auto import conversation_work
        app=self.app();configure_execution(app,PRODUCTION)
        app.detector=Mock();app.activate=Mock();event=Mock();event.is_set.return_value=False
        flows=[Mock(),Mock()]
        flows[0].run.return_value=True;flows[1].run.return_value=False
        flows[0].next_identity=(('prompt','12345'),('run','54321'));flows[0].next_identity_patch=None
        with patch('v2_policy.enabled',return_value=True),patch('conversation_v2.ConversationV2',side_effect=flows) as factory:
            conversation_work(app,123)(event,Mock())
        self.assertEqual(factory.call_count,2)
        self.assertTrue(all(call.kwargs['submit'] for call in factory.call_args_list))
        self.assertEqual(flows[1].expected_start_identity,flows[0].next_identity)
        event.wait.assert_not_called()

    def test_test_worker_constructs_non_submitting_flow_only_once(self):
        from conversation_auto import conversation_work
        app=self.app();configure_execution(app,TEST)
        app.detector=Mock();app.activate=Mock();event=Mock();event.is_set.return_value=False
        flow=Mock();flow.run.return_value=False
        with patch('v2_policy.enabled',return_value=True),patch('conversation_v2.ConversationV2',return_value=flow) as factory:
            conversation_work(app,123)(event,Mock())
        factory.assert_called_once();self.assertFalse(factory.call_args.kwargs['submit'])
