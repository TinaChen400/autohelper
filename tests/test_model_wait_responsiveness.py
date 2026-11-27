import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from integrated_app import RecordedWorkflow
from workflow import Workflow,ReplayFinished,ControlChanged
from vision import Target
from playback import Reading

class ModelWaitResponsivenessTests(unittest.TestCase):
    def flow(self):
        flow=object.__new__(RecordedWorkflow)
        flow.analysis_done=threading.Event();flow.remote_submitted=False
        flow.settings=SimpleNamespace(player_order=('Input','A','B'),short_count=6)
        flow.mouse=Mock();flow.log=Mock();flow.last_image=np.zeros((50,100,3),np.uint8)
        flow.waiting_cursor_step=Mock()
        return flow

    def test_completed_players_skip_full_page_identification(self):
        flow=self.flow();flow.locked_start=True
        image=np.ones((50,100,3),np.uint8)
        flow.observe_players=Mock(return_value=(image,{n:Reading('idle',5,5) for n in flow.settings.player_order}))
        flow.identify=Mock(side_effect=AssertionError('redundant full OCR'))
        flow.confirm_unlocked_players()
        self.assertFalse(flow.locked_start)
        np.testing.assert_array_equal(flow.reference,image)
        self.assertIsNot(flow.reference,image)

    def test_uncertain_unlock_keeps_full_verification(self):
        flow=self.flow();flow.observe_players=Mock(return_value=(flow.last_image,{'A':Reading('locked')}))
        with patch.object(Workflow,'confirm_unlocked_players') as fallback:
            flow.confirm_unlocked_players()
        fallback.assert_called_once_with()

    def test_pending_model_repeats_ordered_three_clip_cycles(self):
        flow=self.flow();counts=[]
        def preview():
            counts.append(flow.settings.short_count)
            if len(counts)==2:flow.analysis_done.set()
        with patch.object(Workflow,'opening_previews',side_effect=preview):flow.opening_previews()
        self.assertEqual(counts,[3,3]);self.assertEqual(flow.settings.short_count,6)
        flow.mouse.wait_observation.assert_called_once_with(.15)

    def test_ready_model_does_not_start_another_preview(self):
        flow=self.flow();flow.analysis_done.set()
        with patch.object(Workflow,'opening_previews') as preview:flow.opening_previews()
        preview.assert_not_called()

    def test_recovery_review_remains_a_single_cycle(self):
        flow=self.flow();flow.review_in_progress=True
        with patch.object(Workflow,'opening_previews') as preview:flow.opening_previews()
        preview.assert_called_once_with()
        self.assertEqual(flow.settings.short_count,6)

    def test_model_completion_interrupts_listening_wait_within_one_poll(self):
        flow=self.flow();clock=[0.]
        def advance(seconds):
            clock[0]+=seconds;flow.analysis_done.set()
        flow.mouse.wait.side_effect=advance
        with patch('workflow.time.monotonic',side_effect=lambda:clock[0]):
            with self.assertRaises(ReplayFinished):flow.preview_wait(1.2)
        self.assertLessEqual(clock[0],.05)

    def pause_flow(self):
        flow=self.flow();flow.supplemental=True;flow.preview_active_since=('A',0.)
        flow.targets={'A':Target('A',(10,10,30,10),(10,30,20,20),'active',1)}
        flow.known_readings={'A':Reading('active',1,20)}
        flow.snapshot=Mock(return_value=flow.last_image);flow.check_page=Mock();flow.detector=Mock()
        flow.mouse.click_box.side_effect=lambda *args,before_press,**kwargs:before_press()
        return flow

    def test_recent_observed_preview_pause_does_not_reocr_the_timer(self):
        flow=self.pause_flow()
        with patch('workflow.time.monotonic',return_value=1.),patch('workflow.glyph_state',return_value='active'),patch('workflow.read_players') as read:
            flow.preview_control('A',flow.targets['A'].button,'active')
        read.assert_not_called();flow.mouse.click_box.assert_called_once()

    def test_pause_does_not_click_if_manual_wait_uses_up_end_margin(self):
        flow=self.pause_flow();clock=[1.];pressed=[]
        def click(*args,before_press,**kwargs):
            clock[0]=19.5;before_press();pressed.append(True)
        flow.mouse.click_box.side_effect=click
        with patch('workflow.time.monotonic',side_effect=lambda:clock[0]),patch('workflow.glyph_state',return_value='active'):
            with self.assertRaises(ControlChanged):flow.preview_control('A',flow.targets['A'].button,'active')
        self.assertEqual(pressed,[])
