import queue
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch

from tasking_cycle import CycleGate,CycleObserver,classify,same_cycle_question,RUNNING_EVIDENCE_MAX_AGE,OBSERVATION_MAX_AGE
from timer_handover import request_takeover,begin_stop


class CycleTests(unittest.TestCase):
    def test_same_prompt_different_run_cannot_resume_old_record(self):
        self.assertFalse(same_cycle_question((('prompt','123'),('run','1')),
                                            (('prompt','123'),('run','2'))))
        self.assertFalse(same_cycle_question((('prompt','123'),('run','1')),(('prompt','123'),)))
    def page(self,kind,session='session',marker=(('prompt','123'),)):
        self.ticks=getattr(self,'ticks',0)+1
        return {'kind':kind,'session':session,'marker':marker,'tab_timer':self.ticks}

    def test_fast_manual_stop_then_task_tab_cannot_reuse_running_portal_evidence(self):
        gate=CycleGate();self.authorize(gate)
        for _ in range(4):
            self.assertIsNone(gate.observe({**self.page('task'),'tab_timer':30}))
        self.assertEqual(gate.phase,'waiting')

    def authorize(self,gate):
        gate.observe(self.page('timing'));gate.observe(self.page('timing'))

    def test_continue_and_shared_selection_alone_cannot_start(self):
        gate=CycleGate()
        for kind in ('portal','task','task','unknown','stopped','task','task'):
            self.assertIsNone(gate.observe(self.page(kind)))
        self.assertEqual(gate.phase,'waiting')

    def test_two_running_observations_then_two_task_frames_start_once(self):
        gate=CycleGate();self.authorize(gate)
        self.assertIsNone(gate.observe(self.page('task')))
        self.assertEqual(gate.observe(self.page('task')),'start')
        self.assertIsNone(gate.observe(self.page('task')))

    def test_changed_session_does_not_combine_running_evidence(self):
        gate=CycleGate()
        gate.observe(self.page('timing','a'));gate.observe(self.page('timing','b'))
        self.assertIsNone(gate.observe(self.page('task')))
        self.assertIsNone(gate.observe(self.page('task')))

    def test_old_or_queued_observations_cannot_start_a_stopped_timer(self):
        now=[100];gate=CycleGate(lambda:now[0]);self.authorize(gate)
        now[0]+=RUNNING_EVIDENCE_MAX_AGE+1
        for _ in range(2):self.assertIsNone(gate.observe(self.page('task')))
        self.authorize(gate)
        stale={**self.page('task'),'observed_at':now[0]-OBSERVATION_MAX_AGE-1}
        self.assertIsNone(gate.observe(stale));self.assertIsNone(gate.evidence_at)

    def test_realistic_full_page_ocr_delay_does_not_discard_running_proof(self):
        now=[100];gate=CycleGate(lambda:now[0])
        for _ in range(2):gate.observe({**self.page('timing'),'observed_at':now[0]-6})
        self.assertIsNone(gate.observe(self.page('task')))
        self.assertEqual(gate.observe(self.page('task')),'start')

    def test_new_task_marker_requires_stable_observation(self):
        gate=CycleGate();self.authorize(gate)
        gate.observe(self.page('task',marker=(('prompt','a'),)))
        self.assertIsNone(gate.observe(self.page('task',marker=(('prompt','b'),))))
        self.assertEqual(gate.observe(self.page('task',marker=(('prompt','b'),))),'start')

    def test_outlier_visit_pauses_before_operator_finishes_stopping(self):
        gate=CycleGate();gate.phase='running'
        self.assertEqual(gate.observe(self.page('timing')),'pause')
        self.assertIsNone(gate.observe(self.page('stopped')))
        gate.paused()
        for _ in range(2):self.assertIsNone(gate.observe(self.page('task')))
        self.authorize(gate);gate.observe(self.page('task'))
        self.assertEqual(gate.observe(self.page('task')),'start')

    def test_no_timer_permission_is_created_by_passive_observation(self):
        with patch('timer_handover.begin_stop') as stop,patch('stop_requests.queue_stop') as queue_stop:
            gate=CycleGate();self.authorize(gate);gate.observe(self.page('task'));gate.observe(self.page('task'))
        stop.assert_not_called();queue_stop.assert_not_called()

    def test_observer_keeps_latest_frame_without_old_backlog(self):
        events=queue.Queue(maxsize=1);observer=CycleObserver(123,events)
        observer.post('page',self.page('timing'));observer.post('page',self.page('stopped'))
        self.assertEqual(events.get_nowait()[1]['kind'],'stopped')

    def test_visible_remote_is_observed_without_stealing_foreground(self):
        import numpy as np
        events=queue.Queue(maxsize=1);observer=CycleObserver(123,events)
        def snapshot(hwnd):
            observer.closed.set()
            return np.zeros((600,1000,3),dtype=np.uint8),None
        with patch('dynamic_app.grab',side_effect=snapshot) as grab, \
             patch('dynamic_app.foreground',return_value=False) as focus, \
             patch('isolated_ocr.IsolatedOCR') as engine, \
             patch('screen_ocr.ui_text_lines',return_value=[]):
            observer.run()
        grab.assert_called_once_with(123);focus.assert_not_called()
        engine.return_value.close.assert_called_once()
        self.assertEqual(events.get_nowait()[0],'page')

    def app(self):
        from integrated_app import IntegratedApp
        app=object.__new__(IntegratedApp)
        app.cycle_observer=SimpleNamespace(heartbeat=time.monotonic(),close=Mock())
        app.cycle_gate=CycleGate();app.cycle_events=queue.Queue();app.cycle_target=123
        app.cycle_resume_folder=None;app.cycle_resume_marker=()
        app.task_future=None;app.cancel=threading.Event();app.root=Mock();app.status=Mock()
        app.audio_workflow=None;app.select_window=Mock(return_value=123)
        return app

    def test_prepare_does_not_run_answer_or_click_website(self):
        app=self.app();app.follow_tasking=Mock(get=Mock(return_value=True))
        app.guard_ready=Mock(return_value=True);app._run_integrated_now=Mock()
        with patch('tasking_cycle.CycleObserver') as observer:
            app.run_integrated()
        observer.return_value.start.assert_called_once()
        app._run_integrated_now.assert_not_called()

    def test_gui_dispatch_only_after_real_start_evidence(self):
        app=self.app();observer=app.cycle_observer
        def launch():app.task_future=Mock(done=Mock(return_value=False))
        app._run_integrated_now=Mock(side_effect=launch);app.resume_remote=Mock()
        for kind in ('timing','timing','task','task'):app.cycle_events.put(('page',self.page(kind)))
        app.poll_tasking_follow(observer)
        app._run_integrated_now.assert_called_once();self.assertEqual(app.cycle_gate.phase,'running')

    def test_gui_pause_claims_manual_before_worker_exit_can_queue_stop(self):
        app=self.app();observer=app.cycle_observer;app.cycle_gate.phase='running'
        app.task_future=Mock(done=Mock(return_value=False))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def takeover():
                decision=request_takeover(root,'run')
                app.cancel.set()
                self.assertFalse(begin_stop(root,'run'))
                return decision
            app.manual_takeover=Mock(side_effect=takeover)
            app.cycle_events.put(('page',self.page('stopped')))
            app.poll_tasking_follow(observer)
        app.manual_takeover.assert_called_once();self.assertEqual(app.cycle_gate.phase,'waiting')
        self.assertIs(app.cycle_observer,observer)

    def test_fault_does_not_turn_into_automatic_manual_takeover(self):
        app=self.app();observer=app.cycle_observer;app.cycle_gate.phase='running'
        app.task_future=Mock(done=Mock(return_value=False));app.cancel.set();app.manual_takeover=Mock()
        app.cycle_events.put(('page',self.page('stopped')))
        app.poll_tasking_follow(observer)
        app.manual_takeover.assert_not_called();self.assertIsNone(app.cycle_observer)

    def test_same_question_resumes_saved_record_instead_of_restarting(self):
        app=self.app();observer=app.cycle_observer
        app.cycle_resume_folder=Path('retained');app.cycle_resume_marker=(('prompt','123'),)
        def resume(folder):app.task_future=Mock(done=Mock(return_value=False))
        app.resume_remote=Mock(side_effect=resume);app._run_integrated_now=Mock()
        for kind in ('timing','timing','task','task'):app.cycle_events.put(('page',self.page(kind)))
        app.poll_tasking_follow(observer)
        app.resume_remote.assert_called_once_with(Path('retained'));app._run_integrated_now.assert_not_called()

    def test_resume_waits_for_old_model_to_exit_before_reusing_record(self):
        app=self.app();observer=app.cycle_observer
        done=threading.Event()
        app.audio_workflow=SimpleNamespace(analysis_started_at=1,analysis_done=done)
        app.cycle_resume_folder=Path('retained');app.cycle_resume_marker=(('prompt','123'),)
        app.resume_remote=Mock();app._run_integrated_now=Mock()
        for kind in ('timing','timing','task','task'):app.cycle_events.put(('page',self.page(kind)))
        app.poll_tasking_follow(observer)
        app.resume_remote.assert_not_called();app._run_integrated_now.assert_not_called()
        self.assertIs(app.cycle_observer,observer);self.assertEqual(app.cycle_gate.phase,'waiting')

    def test_real_classifier_requires_exact_task_host(self):
        import numpy as np
        def line(text,y=10):return (np.array([[10,y],[250,y],[250,y+15],[10,y+15]]),text,.99)
        self.assertEqual(classify([line('multimango.com/tasks/262029-omni-tts-elo')],600)['kind'],'task')
        self.assertEqual(classify([line('evilmultimango.com/tasks/fake')],600)['kind'],'unknown')
        self.assertEqual(classify([line('multimango.com/tasks')],600)['kind'],'unknown')
