import tempfile
import threading
import subprocess
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch

from integrated_app import IntegratedApp
from audio_lab.pipeline import run_cancellable


class StopTests(unittest.TestCase):
    def test_testing_stop_shows_real_reason_without_outlier_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            app=self.app(Path(directory));app.run_test_mode=True
            app.guard_stop_reason='A 开始前未读清起点和总时长'
            app.update_dashboard()
            message=app.status.set.call_args.args[0]
            self.assertIn(app.guard_stop_reason,message)
            self.assertIn('测试模式未请求停止网页 Timer',message)
            self.assertNotIn('请立即查看 Outlier',message)

    def test_unconfirmed_timer_does_not_hide_capture_failure(self):
        app=object.__new__(IntegratedApp)
        app.health_monitor=SimpleNamespace(reason='A: 未观察到起播')
        flow=SimpleNamespace(capture_validation_failure='A: 首轮播放状态观察不足。')
        with patch('fault_guard.read',return_value={'state':'failed','confirmed':False,'reason':'未取得焦点'}), \
                patch('compact_ui.show_health_alert') as show:
            IntegratedApp.update_health_alert(app,False,flow)
        detail=show.call_args.args[1]['detail']
        self.assertIn('首轮播放状态观察不足',detail)
        self.assertIn('未取得焦点',detail)

    def test_first_round_dashboard_identifies_the_player_currently_running(self):
        with tempfile.TemporaryDirectory() as directory:
            app=self.app(Path(directory));app.task_future.done.return_value=False
            app.audio_workflow.current_player='A';app.audio_workflow.round_captured=False
            app.audio_workflow.capture_repair_pending=False
            with patch('assistant.u.GetAsyncKeyState',return_value=0):app.update_dashboard()
            app.question_stage.set.assert_called_with('本轮第 1 题 · 首轮录音 · 正在播放 A')

    def app(self,folder):
        (folder/'artifacts').mkdir(exist_ok=True)
        patcher=patch('integrated_app.ROOT',folder);patcher.start();self.addCleanup(patcher.stop)
        flow=SimpleNamespace(audio_folder=folder,task_started_monotonic=10,
            comparison_record=SimpleNamespace(started=10,data={'question_progress':{'label':'首轮录音'}}),
            analysis_done=threading.Event(),analysis_started_at=None,
            capture_repair_pending=True,rating_observer=SimpleNamespace(stopped=threading.Event()))
        app=object.__new__(IntegratedApp)
        app.audio_workflow=flow;app.cancel=threading.Event();app.generation=0
        app.task_future=Mock();app.task_future.done.return_value=True
        for name in ('status','audio_status','question_stage','question_duration','model_duration',
                     'start_button','stop_button','root','update_health_alert'):
            setattr(app,name,Mock())
        for name in ('health_frame','health_title','health_detail','health_before'):
            setattr(app,name,Mock())
        return app

    def test_stop_freezes_time_and_does_not_show_recording_as_active(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);app=self.app(folder)
            with patch('integrated_app.time.monotonic',return_value=30):app.stop()
            with patch('integrated_app.time.monotonic',return_value=100):app.update_dashboard()
            app.question_duration.set.assert_called_with('20.0 秒')
            app.question_stage.set.assert_called_with('本轮第 1 题 · 已停止')
            app.model_duration.set.assert_called_with('已停止 · 未完成评价')
            self.assertTrue(app.cancel.is_set())
            self.assertTrue(app.audio_workflow.rating_observer.stopped.is_set())
            self.assertTrue(all((folder/n).exists() for n in ('STOP','FOLLOW_STOP','STOP_ANALYSIS')))
            app.start_button.configure.assert_called_with(state='normal',text='开始新一轮')

    def test_pending_cleanup_is_explicit_and_cannot_start_second_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            app=self.app(Path(directory));app.stop();app.task_future.done.return_value=False
            app.update_dashboard()
            app.start_button.configure.assert_called_with(state='disabled',text='正在停止…')
            app.question_stage.set.assert_called_with('本轮第 1 题 · 正在停止后台任务')

    def test_stop_returns_focus_to_remote_before_background_guard_controls_it(self):
        with tempfile.TemporaryDirectory() as directory:
            app=self.app(Path(directory));app.guard_run_id='active-run'
            app.write_runtime_status=Mock();app.audio_workflow.hwnd=123
            with patch('assistant.u.IsWindow',return_value=True), \
                 patch('assistant.u.ShowWindow') as show, \
                 patch('assistant.u.SetForegroundWindow') as focus:
                app.stop()
                self.assertTrue(app.cancel.is_set())
                show.assert_called_once_with(123,9)
                focus.assert_called_once_with(123)

    def test_stop_never_focuses_a_disappeared_remote_window(self):
        with tempfile.TemporaryDirectory() as directory:
            app=self.app(Path(directory));app.guard_run_id='active-run'
            app.write_runtime_status=Mock();app.audio_workflow.hwnd=123
            with patch('assistant.u.IsWindow',return_value=False), \
                 patch('assistant.u.SetForegroundWindow') as focus:
                app.stop();focus.assert_not_called()

    def test_cancel_terminates_owned_model_process_and_waits_for_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);worker=Mock();worker.poll.return_value=None
            (folder/'STOP_ANALYSIS').touch()
            # Marker before launch must prevent any new model process.
            with patch('audio_lab.pipeline.subprocess.Popen',return_value=worker) as launch:
                with self.assertRaisesRegex(RuntimeError,'停止'):run_cancellable(folder,['model'],30)
                launch.assert_not_called()
            (folder/'STOP_ANALYSIS').unlink()
            worker.poll.side_effect=None
            def launched(*args,**kwargs):
                (folder/'STOP_ANALYSIS').touch();return worker
            def stop_tree(owned):
                owned.terminate();owned.wait(timeout=5)
            with patch('audio_lab.pipeline.subprocess.Popen',side_effect=launched), \
                    patch('model_process.stop_owned_tree',side_effect=stop_tree) as retire:
                with self.assertRaisesRegex(RuntimeError,'停止'):run_cancellable(folder,['model'],30)
            retire.assert_called_once_with(worker)
            worker.terminate.assert_called_once();worker.wait.assert_called_once_with(timeout=5)

    def test_real_model_worker_exits_when_cancel_marker_arrives(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);processes=[]
            original=subprocess.Popen
            def launch(*args,**kwargs):
                process=original(*args,**kwargs);processes.append(process);return process
            timer=threading.Timer(.4,lambda:(folder/'STOP_ANALYSIS').touch())
            began=time.monotonic();timer.start()
            try:
                with patch('audio_lab.pipeline.subprocess.Popen',side_effect=launch):
                    with self.assertRaisesRegex(RuntimeError,'停止'):
                        run_cancellable(folder,[sys.executable,'-c','import time; time.sleep(30)'],35)
                self.assertLess(time.monotonic()-began,5)
                self.assertIsNotNone(processes[0].poll())
            finally:timer.cancel();timer.join()


if __name__=='__main__':unittest.main()
