import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from integrated_app import IntegratedApp
from phone_notify import NotificationQueue, deliver_pending, enqueue, OUTBOX_WAKE
from audio_lab.durable_io import write_json
from timer_handover import request_takeover


class RuntimeSnapshotTests(unittest.TestCase):
    def app(self):
        app=object.__new__(IntegratedApp)
        app.audio_workflow=None;app.cancel=threading.Event();app.root=Mock()
        app.guard_started=100.;app.health_monitor=SimpleNamespace(progress_at=0.,failures={})
        app.question_duration=Mock(get=Mock(return_value='1'))
        app.model_duration=Mock(get=Mock(return_value='1'))
        app.status=Mock(get=Mock(return_value='waiting'))
        return app

    def test_routine_snapshots_reduce_writes_and_schedule_stays_responsive(self):
        app=self.app();now=[0.]
        with patch('integrated_app.time.monotonic',side_effect=lambda:now[0]),patch('integrated_app.write_json') as write:
            for tick in range(41):
                now[0]=tick/4
                app.question_duration.get.return_value=str(tick)
                app.write_runtime_status()
            self.assertEqual(write.call_count,11)
            self.assertEqual(app.root.after.call_count,41)
            self.assertTrue(all(c.args[0]==250 for c in app.root.after.call_args_list))

    def test_cancel_phase_worker_and_explicit_lifecycle_are_immediate(self):
        app=self.app()
        with patch('integrated_app.time.monotonic',return_value=0.),patch('integrated_app.write_json') as write:
            app.write_runtime_status()
            app.cancel.set();app.write_runtime_status()
            self.assertTrue(write.call_args.args[1]['cancel_requested'])
            self.assertEqual(write.call_count,2)
            app.status.get.return_value='fault';app.write_runtime_status()
            self.assertEqual(write.call_count,3)
            app.worker_watch=Mock();app.worker_watch.snapshot.return_value={'finished':True,'phase':'finished','checkpoint_epoch':0}
            app.write_runtime_status();self.assertEqual(write.call_count,4)
            app.write_runtime_status(schedule=False);self.assertEqual(write.call_count,5)

    def test_failed_write_retries_and_analysis_clock_conversion_does_not_force_writes(self):
        app=self.app();app.audio_workflow=SimpleNamespace(analysis_started_at=0.,analysis_done=threading.Event())
        with patch('integrated_app.time.monotonic',return_value=1.),patch('integrated_app.time.time',side_effect=[100.+n/10000 for n in range(100)]),patch('integrated_app.write_json') as write:
            write.side_effect=[OSError('unavailable'),None,None]
            app.write_runtime_status();app.write_runtime_status();app.write_runtime_status()
            self.assertEqual(write.call_count,2)
            self.assertEqual(app.root.after.call_count,3)


class NotificationQueueTests(unittest.TestCase):
    config={'enabled':True,'token_dpapi':'fake','chat_id':'12345'}

    def deliver(self,root,queue,sender,now):
        with patch('phone_notify.settings',return_value=self.config),patch('phone_notify.crypt_token',return_value='fake'):
            deliver_pending(root,sender,now=now,queue=queue)

    def test_780_terminal_receipts_are_not_reread_each_poll_or_reconciliation(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/nov26_background_io/incident.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'artifacts/notification_outbox';folder.mkdir(parents=True)
            for n in range(fixture['outbox_files']):
                (folder/f'{n}.json').write_text(json.dumps({'state':'sent','attempts':0,'next_attempt':0,'text':'saved'}))
            mono=[0.];queue=NotificationQueue(root,clock=lambda:mono[0])
            original=Path.read_text
            with patch.object(Path,'read_text',autospec=True,side_effect=original) as reads:
                for n in range(41):
                    mono[0]=float(n);self.assertEqual(queue.candidates(100+n),[])
                self.assertEqual(reads.call_count,780)

    def test_new_file_wakes_and_cross_process_discovery_works_without_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);queue=NotificationQueue(root);sender=Mock(return_value={'message_id':1})
            self.assertEqual(queue.candidates(100),[])
            OUTBOX_WAKE.clear();enqueue('alert','new',root)
            self.assertTrue(OUTBOX_WAKE.is_set())
            self.deliver(root,queue,sender,100);sender.assert_called_once()
            # Simulate another process with an independent wake event.
            write_json(root/'artifacts/notification_outbox/external.json',{'state':'pending','attempts':0,'next_attempt':0,'text':'external'})
            OUTBOX_WAKE.clear()
            self.deliver(root,queue,sender,101);self.assertEqual(sender.call_count,2)
            self.deliver(root,queue,sender,102);self.assertEqual(sender.call_count,2)

    def test_retry_deadline_and_restart_keep_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);enqueue('alert','retry',root);queue=NotificationQueue(root)
            sender=Mock(side_effect=[RuntimeError('secret'),{'message_id':2}])
            self.deliver(root,queue,sender,100)
            self.deliver(root,queue,sender,119);self.assertEqual(sender.call_count,1)
            self.deliver(root,NotificationQueue(root),sender,120)
            self.deliver(root,NotificationQueue(root),sender,121)
            self.assertEqual(sender.call_count,2)
            saved=(root/'artifacts/notification_outbox/retry.json').read_text(encoding='utf-8')
            self.assertNotIn('secret',saved);self.assertEqual(json.loads(saved)['state'],'sent')

    def test_manual_takeover_cancels_cached_pending_before_send(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);enqueue('alert','old',root,cancel_on_manual_run='run')
            queue=NotificationQueue(root);queue.candidates(100)
            request_takeover(root,'run');sender=Mock()
            self.deliver(root,queue,sender,100);sender.assert_not_called()
            self.assertEqual(json.loads((root/'artifacts/notification_outbox/old.json').read_text(encoding='utf-8'))['state'],'cancelled')
            self.assertEqual(queue.pending,{})

    def test_corrupt_receipt_does_not_hide_new_alert_or_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);enqueue('alert','new',root)
            bad=root/'artifacts/notification_outbox/bad.json';bad.write_text('{bad')
            queue=NotificationQueue(root);sender=Mock(return_value={'message_id':1})
            self.deliver(root,queue,sender,100);sender.assert_called_once()
            write_json(bad,{'state':'pending','attempts':0,'next_attempt':0,'text':'repaired'})
            self.deliver(root,queue,sender,101);self.assertEqual(sender.call_count,2)

    def test_disabled_notifications_do_not_spin_or_send_and_can_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);enqueue('alert','new',root);queue=NotificationQueue(root);sender=Mock()
            with patch('phone_notify.settings',return_value={'enabled':False}):
                deliver_pending(root,sender,now=100,queue=queue)
            sender.assert_not_called();self.assertEqual(queue.delay(100),1.)
            self.deliver(root,queue,sender,101);sender.assert_called_once()

    def test_locked_old_receipt_does_not_block_new_alert_and_retries_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);enqueue('old','a_locked',root);enqueue('new','z_alert',root)
            locked=root/'artifacts/notification_outbox/a_locked.json'
            mono=[0.];queue=NotificationQueue(root,clock=lambda:mono[0])
            original=Path.read_text
            def read(path,*args,**kwargs):
                if path==locked:raise PermissionError('locked')
                return original(path,*args,**kwargs)
            sender=Mock(return_value={'message_id':1})
            with patch.object(Path,'read_text',autospec=True,side_effect=read):
                self.deliver(root,queue,sender,100)
            sender.assert_called_once()
            mono[0]=1.
            self.deliver(root,queue,sender,101)
            self.assertEqual(sender.call_count,2)

    def test_delivery_worker_close_and_wake_use_cached_queue(self):
        from phone_notify import delivery_worker
        closed=threading.Event();calls=[]
        def deliver(root,*,queue):
            calls.append(queue)
            if len(calls)==2:closed.set()
        with patch('phone_notify.deliver_pending',side_effect=deliver),patch.object(OUTBOX_WAKE,'wait',return_value=True) as wait:
            delivery_worker(Path('unused_offline_fixture'),closed)
        self.assertIs(calls[0],calls[1]);wait.assert_called_once_with(1.)
