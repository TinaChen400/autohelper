import unittest
import random
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from integrated_app import RecordedWorkflow
from continuous_runner import ContinuousRunner


class WaitingAndShortPolicyTests(unittest.TestCase):
    def flow(self):
        flow=object.__new__(RecordedWorkflow)
        flow.rng=random.Random(3);flow.targets={};flow.log=Mock()
        flow.mouse=Mock(geometry=(0,0,1000,800))
        flow.mouse.position.return_value=(500,400)
        flow.mouse.observation_glide.return_value=True
        return flow

    def test_waiting_keeps_cursor_still_and_does_not_click(self):
        flow=self.flow();im=np.zeros((800,1000,3),np.uint8)
        with patch('integrated_app.time.monotonic',return_value=100):
            flow.waiting_cursor_step(im);flow.waiting_cursor_step(im)
        flow.mouse.observation_glide.assert_not_called()
        flow.mouse.click_box.assert_not_called()

    def test_waiting_motion_avoids_player_control(self):
        flow=self.flow();flow.targets={'A':SimpleNamespace(label=(400,300,200,200),button=(490,390,30,30))}
        flow.waiting_cursor_step(np.zeros((800,1000,3),np.uint8))
        flow.mouse.observation_glide.assert_not_called()

    def test_after_first_round_no_extra_full_replay_is_dispatched(self):
        flow=self.flow();flow.click=Mock();flow.settle_and_follow=Mock()
        flow.replay_rounds()
        flow.click.assert_not_called();flow.settle_and_follow.assert_not_called()
        flow.log.assert_called_once_with('replay_plan',count=0,policy='short_previews_after_complete_first_round')

    def test_recognition_scope_clears_glide_before_returning_to_clicks(self):
        flow=self.flow();flow.last_image=np.zeros((800,1000,3),np.uint8)
        flow.mouse.gaze_lock=threading.RLock();flow.mouse.observation_path='pending'
        with flow.recognition_wait():pass
        self.assertIsNone(flow.mouse.observation_path)
        flow.mouse.click_box.assert_not_called()

    def test_rating_ocr_enters_and_exits_waiting_scope(self):
        from vision import Detector
        detector=object.__new__(Detector);detector.ocr=Mock();events=[]
        @contextmanager
        def waiting():
            events.append('enter')
            try:yield
            finally:events.append('exit')
        detector.recognition_wait=waiting
        with patch('screen_ocr.ui_text_lines',return_value=['recognized']):
            self.assertEqual(detector.rating_lines(np.zeros((20,20,3),np.uint8)),['recognized'])
        self.assertEqual(events,['enter','exit'])

    def recovery_flow(self):
        flow=self.flow();flow.event=threading.Event();flow.hwnd=99
        flow.grab=Mock(return_value=(np.zeros((800,1000,3),np.uint8),None))
        flow.round_captured=True;flow.capture_verified=True;flow.remote_submitted=False
        flow.capture_repair_pending=False;flow.recovery_identity={'marker':(('prompt','123'),)}
        flow.targets={name:SimpleNamespace(label=(50,200,100,20),button=(50,300,30,30)) for name in ('A','B')}
        flow.settings=SimpleNamespace(short_count=6,short_min=1,short_max=2)
        flow.analysis_done=threading.Event();flow.review_in_progress=False
        flow.verify_recovery_identity=Mock();flow.opening_previews=Mock()
        return flow

    def test_yellow_recovery_keeps_cursor_still_and_short_listens_only_on_verified_question(self):
        flow=self.recovery_flow();observed=[]
        flow.opening_previews.side_effect=lambda:observed.append((flow.settings.short_count,flow.recovery_preview_active,flow.review_in_progress))
        flow.recovery_wait_step()
        flow.mouse.observation_glide.assert_not_called()
        flow.verify_recovery_identity.assert_called_once();flow.opening_previews.assert_called_once()
        self.assertEqual(observed,[(2,True,False)])
        self.assertEqual(flow.settings.short_count,6);self.assertFalse(flow.review_in_progress)
        flow.recovery_wait_step();flow.opening_previews.assert_called_once()

    def test_ready_model_prevents_recovery_short_listening(self):
        flow=self.recovery_flow();flow.analysis_done.set()
        flow.recovery_wait_step()
        flow.opening_previews.assert_not_called();flow.verify_recovery_identity.assert_not_called()

    def test_model_ready_during_identity_check_prevents_recovery_preview(self):
        flow=self.recovery_flow();flow.verify_recovery_identity.side_effect=flow.analysis_done.set
        flow.recovery_wait_step();flow.opening_previews.assert_not_called()

    def test_stopped_recovery_neither_moves_nor_clicks(self):
        flow=self.recovery_flow();flow.event.set();flow.recovery_wait_step()
        flow.grab.assert_not_called();flow.mouse.observation_glide.assert_not_called()
        flow.verify_recovery_identity.assert_not_called();flow.opening_previews.assert_not_called()

    def test_unknown_question_or_unverified_capture_or_submit_never_short_listens(self):
        for changes in ({'capture_verified':False},{'remote_submitted':True},{'capture_repair_pending':True}):
            flow=self.recovery_flow()
            for key,value in changes.items():setattr(flow,key,value)
            flow.recovery_wait_step();flow.opening_previews.assert_not_called()
        flow=self.recovery_flow();flow.verify_recovery_identity.side_effect=RuntimeError('题号变化')
        flow.recovery_wait_step();flow.opening_previews.assert_not_called()

    def test_recovery_wait_uses_existing_owner_and_stops_when_cancelled(self):
        event=Mock();event.is_set.return_value=False;event.wait.return_value=False
        flow=SimpleNamespace(recovery_wait_step=Mock())
        runner=ContinuousRunner(event,Mock(),Mock(),lambda:True,lambda:False);runner.waiting_flow=flow
        self.assertTrue(runner.wait(.2));flow.recovery_wait_step.assert_called_once()
        event.is_set.return_value=True
        self.assertFalse(runner.wait(.2));flow.recovery_wait_step.assert_called_once()
