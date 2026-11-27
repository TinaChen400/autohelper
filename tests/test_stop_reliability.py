import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import cv2

from isolated_ocr import IsolatedOCR
from remote_timer import stop_remote_timer, timer_page
from screen_ocr import ui_text_lines

ROOT=Path(__file__).resolve().parents[1]


class ReliabilityTests(unittest.TestCase):
    def test_real_ocr_process_can_die_and_restart_without_killing_owner(self):
        engine=IsolatedOCR();self.addCleanup(engine.close)
        image=cv2.imread(str(ROOT/'tests/fixtures/outlier_running_timer.png'))
        self.assertTrue(timer_page(ui_text_lines(engine,image,100),image.shape[0])['verified'])
        old=engine.process.pid
        engine.process.terminate();engine.process.join(timeout=3)
        self.assertTrue(timer_page(ui_text_lines(engine,image,100),image.shape[0])['verified'])
        self.assertNotEqual(old,engine.process.pid)
        # Simultaneous consumers must share serialized native inference.
        with ThreadPoolExecutor(max_workers=3) as pool:
            results=list(pool.map(lambda _:timer_page(ui_text_lines(engine,image,100),image.shape[0]),range(3)))
        self.assertTrue(all(row['verified'] for row in results))

    def test_real_ocr_hang_is_bounded_and_next_call_rebuilds(self):
        engine=IsolatedOCR(timeout=.001);self.addCleanup(engine.close)
        image=cv2.imread(str(ROOT/'tests/fixtures/outlier_running_timer.png'))
        started=time.monotonic()
        with self.assertRaisesRegex(RuntimeError,'退出或超时'):ui_text_lines(engine,image,100)
        self.assertLess(time.monotonic()-started,3)
        self.assertIsNone(engine.process)
        engine.timeout=15
        self.assertTrue(timer_page(ui_text_lines(engine,image,100),image.shape[0])['verified'])

    def test_timer_deadline_covers_whole_owned_worker_and_rejects_stale_success(self):
        process=Mock(pid=12345);process.wait.side_effect=[subprocess.TimeoutExpired('worker',.1),0]
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            path=Path(directory)/'timer_result.json';path.write_text('{"confirmed":true}')
            with patch('subprocess.Popen',return_value=process),patch('subprocess.run') as kill:
                result=stop_remote_timer(123,directory,timeout=.1)
            self.assertFalse(result['confirmed']);self.assertIn('硬时限',result['reason'])
            self.assertFalse(path.exists())
            kill.assert_called_once()
            self.assertEqual(kill.call_args.args[0],['taskkill','/PID','12345','/T','/F'])

    def test_real_timer_worker_with_nonexistent_window_never_inputs(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            result=stop_remote_timer(-999,Path(directory),timeout=10)
        self.assertFalse(result['confirmed']);self.assertIn('窗口不存在',result['reason'])

    def test_pending_timer_never_displays_frozen_or_allows_restart(self):
        from integrated_app import IntegratedApp
        app=object.__new__(IntegratedApp);app.guard_run_id='run1';app.status=Mock()
        with patch('fault_guard.read',return_value={'run_id':'run1','state':'failed','confirmed':False}):
            self.assertFalse(app.timer_restart_allowed())
        self.assertIn('尚未确认',app.status.set.call_args.args[0])
        with patch('fault_guard.read',return_value={'run_id':'run1','state':'confirmed','confirmed':True}):
            self.assertTrue(app.timer_restart_allowed())

    def test_network_delivery_does_not_block_fault_detection(self):
        from phone_notify import delivery_worker,enqueue,OUTBOX_WAKE
        started=threading.Event();release=threading.Event();closed=threading.Event()
        def sender(*args):started.set();release.wait(3);return {'message_id':1}
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            root=Path(directory);enqueue('测试告警','test',root)
            with patch('phone_notify.settings',return_value={'enabled':True,'token_dpapi':'fake','chat_id':'12345'}), \
                 patch('phone_notify.crypt_token',return_value='fake'),patch('phone_notify.telegram_api',sender):
                # Default argument binding is intentionally avoided here.
                from phone_notify import deliver_pending
                thread=threading.Thread(target=lambda:deliver_pending(root,send=sender));thread.start()
                try:
                    self.assertTrue(started.wait(1))
                    from fault_guard import Guardian
                    began=time.monotonic()
                    process=Mock();process.state.return_value='gone'
                    guard=Guardian(root,stop_timer=Mock(return_value={'confirmed':False,'reason':'断连'}),
                                   process_ref=lambda _:process)
                    guard.handle({'run_id':'run1','pid':123,'progress':{}},'测试崩溃')
                    self.assertLess(time.monotonic()-began,.5)
                    self.assertEqual(len(list((root/'artifacts/notification_outbox').glob('fault_*.json'))),2)
                finally:release.set();thread.join(3)

    def test_held_escape_from_stop_is_ignored_until_release_then_new_escape_cancels(self):
        from human_mouse import HumanMouse
        mouse=object.__new__(HumanMouse);mouse.escape_ready=False
        with patch('human_mouse.u.GetAsyncKeyState',side_effect=[0x8000,0x8000,0,0x8000]):
            self.assertFalse(mouse.escape_requested());self.assertFalse(mouse.escape_requested())
            self.assertFalse(mouse.escape_requested());self.assertTrue(mouse.escape_requested())

    def test_activity_distinguishes_real_clicks_from_waiting_and_stopped(self):
        from integrated_app import workflow_activity
        from types import SimpleNamespace
        flow=SimpleNamespace(mouse=SimpleNamespace(last_click_at=10),worker_status='正在重新核对题号')
        self.assertIn('5 秒前',workflow_activity(True,flow,15))
        self.assertIn('线程运行中',workflow_activity(True,flow,15))
        self.assertIn('已停止',workflow_activity(False,flow,15))
        flow.mouse=SimpleNamespace()
        self.assertIn('尚未发送点击',workflow_activity(True,flow,15))


if __name__=='__main__':unittest.main()
