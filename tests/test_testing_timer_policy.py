import tempfile,threading,unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from integrated_app import IntegratedApp
from fault_guard import Guardian

class TestingTimerPolicyTests(unittest.TestCase):
 def app(self):
  app=object.__new__(IntegratedApp)
  app.test_mode_var=SimpleNamespace(get=lambda:True)
  app.run_test_mode=True;app.guard_run_id='test_fixture'
  app.cancel=threading.Event();app.generation=0
  app.status=Mock();app.audio_status=Mock();app.audio_workflow=None
  app.root=Mock();app.escape_hotkey=Mock();app.stop_tasking_follow=Mock()
  app.write_runtime_status=Mock();app.guard_ready=Mock()
  return app

 def test_testing_start_does_not_arm_timer_sentinel(self):
  app=self.app()
  with patch('dynamic_app.DynamicApp.start_task') as start,patch('timer_sentinel.arm') as arm:
   app.start_task(Mock())
  start.assert_called_once();arm.assert_not_called();app.guard_ready.assert_not_called()
  self.assertTrue(app.guard_run_id.startswith('test_'))
  self.assertIsNone(app.worker_watch)

 def test_stop_only_stops_local_work_without_timer_or_focus_actions(self):
  app=self.app()
  with patch('stop_requests.queue_stop') as stop,patch('integrated_app.write_json') as write,patch('assistant.u.SetForegroundWindow') as focus:
   app.stop()
  stop.assert_not_called();write.assert_not_called();focus.assert_not_called()
  self.assertTrue(app.cancel.is_set())
  self.assertIn('未请求停止',app.status.set.call_args.args[0])

 def test_failed_worker_does_not_queue_timer_cleanup(self):
  app=self.app()
  with patch('stop_requests.queue_stop') as stop,patch('integrated_app.write_json') as write:
   app.worker_exited(Mock(),app.cancel)
  stop.assert_not_called();write.assert_not_called()

 def test_manual_pause_uses_testing_policy(self):
  app=self.app();app.stop=Mock()
  self.assertEqual(app.manual_takeover()['state'],'manual')
  self.assertTrue(app.stop.call_args.kwargs['keep_timer'])

 def test_guard_ignores_testing_run_but_still_arms_production(self):
  for testing in (True,False):
   with self.subTest(testing=testing),tempfile.TemporaryDirectory() as tmp:
    guard=Guardian(tmp,process_ref=Mock(),clock=lambda:100,sleep=Mock())
    guard.handle=Mock()
    guard.tick({'run_id':'fixture','running':True,'test_mode':testing,'pid':123,'process_created':'birth'})
    self.assertEqual(bool(guard.state.get('active')),not testing)
    guard.handle.assert_not_called()
