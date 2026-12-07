import json,tempfile,unittest,threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from v2_phone_notify import queue_failure,install

class PhoneTests(unittest.TestCase):
 def app(self):
  return SimpleNamespace(generation=4,run_test_mode=True,conversation_phase='submit',
   conversation_workflow=SimpleNamespace(identity=(('prompt','16454226'),('run','35933')),folder='saved_question',v2_stage='submit'),
   root=Mock())
 def test_timer_disabled_errors_still_queue_once_per_failure(self):
  with tempfile.TemporaryDirectory() as tmp:
   app=self.app();payload={'message':'窗口遮挡','stage':'run'}
   first=queue_failure(app,payload,Path(tmp));self.assertEqual(queue_failure(app,payload,Path(tmp)),first)
   files=list((Path(tmp)/'artifacts/notification_outbox').glob('*.json'));self.assertEqual(len(files),1)
   row=json.loads(files[0].read_text(encoding='utf-8'))
   self.assertIn('16454226',row['text']);self.assertIn('窗口遮挡',row['text'])
   self.assertIn('提交后确认换题',row['text'])
   app.generation+=1;self.assertNotEqual(queue_failure(app,payload,Path(tmp)),first)
 def test_disconnected_network_retains_retry_without_timer_calls(self):
  from phone_notify import deliver_pending
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);queue_failure(self.app(),{'message':'故障'},root)
   with patch('phone_notify.settings',return_value={'enabled':True,'token_dpapi':'x','chat_id':'paired'}),\
        patch('phone_notify.crypt_token',return_value='test'),patch('phone_notify.telegram_api'):
    deliver_pending(root,send=Mock(side_effect=OSError('offline')),now=100)
   receipt=json.loads(next((root/'artifacts/notification_outbox').glob('*.json')).read_text(encoding='utf-8'))
   self.assertEqual(receipt['state'],'pending');self.assertEqual(receipt['attempts'],1)
 def test_install_observes_errors_and_starts_only_notification_worker(self):
  app=self.app()
  with patch('compact_ui.show_task_error') as original,patch('phone_notify.delivery_worker'),\
       patch('v2_phone_notify.threading.Thread') as thread,patch('v2_phone_notify.queue_failure') as queue:
   install(app);install(app)
   import compact_ui
   compact_ui.show_task_error(app,{'message':'error'})
   original.assert_called_once();queue.assert_called_once();thread.assert_called_once()
 def test_submission_mode_never_changes_timer_policy(self):
  from v2_dashboard import configure_execution,PRODUCTION,TEST
  app=SimpleNamespace(local_work_pending=lambda:False,test_mode_var=Mock())
  configure_execution(app,PRODUCTION);configure_execution(app,TEST)
  app.test_mode_var.set.assert_not_called()
 def test_failure_stop_notifies_but_manual_stop_does_not(self):
  app=self.app();original_stop=Mock();app.stop=original_stop
  with patch('compact_ui.show_task_error'),patch('v2_phone_notify.threading.Thread'),patch('v2_phone_notify.queue_failure') as queue:
   install(app);app.stop(reason='助手界面回调失败：RuntimeError',keep_timer=True)
   queue.assert_called_once();original_stop.assert_called_with(reason='助手界面回调失败：RuntimeError',keep_timer=True)
   app.stop();app.stop(reason='用户关闭了助手窗口')
   self.assertEqual(queue.call_count,1)
 def test_error_does_not_leave_false_model_wait_but_retains_ready_reason(self):
  for preview,replace in [('本题 rationale：等待模型生成。',True),('A sounds hesitant, so I pick B.',False)]:
   app=self.app();app.rationale_preview=Mock();app.rationale_preview.get.return_value=preview
   with patch('compact_ui.show_task_error'),patch('v2_phone_notify.threading.Thread'),patch('v2_phone_notify.queue_failure'):
    install(app)
    import compact_ui
    compact_ui.show_task_error(app,{'message':'focus timeout'})
    self.assertEqual(app.rationale_preview.set.called,replace)
