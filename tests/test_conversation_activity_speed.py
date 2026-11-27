import threading
import unittest
from unittest.mock import Mock,patch
import numpy as np
from conversation_auto import ConversationAuto
from tests import test_conversation_start as start_tests


class ActivitySpeedTests(unittest.TestCase):
    def test_read_only_ocr_activity_stops_its_worker_when_scan_finishes(self):
        flow=self.flow();flow.activity_glide=Mock()
        image=flow.grab.return_value[0]
        with flow.recognition_activity(image):
            flow.activity_glide.assert_called_once_with(image)
        self.assertFalse(flow.event.is_set())

    def flow(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.background_listening=True;flow.event=threading.Event()
        flow.mouse=Mock();flow.hwnd=1
        flow.grab=Mock(return_value=(np.zeros((850,1453,3),np.uint8),None))
        return flow

    def test_waiting_motion_is_disabled_by_default(self):
        flow=self.flow()
        flow.model_wait_motion()
        flow.grab.assert_not_called();flow.mouse.observation_glide.assert_not_called()

    def test_motion_is_nonblocking_throttled_and_needs_no_ocr(self):
        flow=self.flow();flow.waiting_motion_enabled=True
        flow.read_player=Mock(side_effect=AssertionError('extra OCR'))
        with patch('conversation_auto.time.monotonic',return_value=10):
            flow.model_wait_motion();flow.model_wait_motion()
        flow.mouse.observation_glide.assert_called_once()
        flow.mouse.move.assert_not_called();flow.mouse.wait.assert_not_called()
        flow.mouse.check.assert_not_called();flow.grab.assert_called_once()

    def test_cancellation_disables_motion(self):
        flow=self.flow();flow.event.set();flow.activity_glide()
        flow.grab.assert_not_called();flow.mouse.observation_glide.assert_not_called()

    def test_optional_motion_failure_cannot_fail_inference(self):
        flow=self.flow();flow.mouse.observation_glide.side_effect=RuntimeError('manual')
        flow.activity_glide()

    def test_top_already_visible_needs_only_one_observation(self):
        flow=self.flow();frame=start_tests.StartTransitionTests().frame()
        flow.observe=Mock(return_value=frame);flow.scroll_page=Mock()
        self.assertIs(flow.top()[0],frame[0])
        flow.observe.assert_called_once();flow.scroll_page.assert_not_called()

    def test_missing_header_still_scrolls_and_rechecks(self):
        flow=self.flow();frame=start_tests.StartTransitionTests().frame();frame[1].clear()
        flow.observe=Mock(return_value=frame);flow.scroll_page=Mock()
        flow.top()
        self.assertEqual(flow.observe.call_count,2);flow.scroll_page.assert_called_once()

    def test_start_rebinds_known_gate_transition_once_without_crop_retries(self):
        helper=start_tests.StartTransitionTests();post=helper.frame(False,1,'pause')
        flow=helper.flow([helper.frame(),post]);flow.bind_identity_pixels=Mock()
        flow.fast_start_poll=True;frame=helper.frame(True,1,'pause')
        flow.read_player=Mock(return_value=(frame[0],frame[2]['A']))
        flow.same_identity_pixels=Mock(return_value=True)
        flow.ensure_listening_started()
        self.assertEqual(flow.observe.call_count,2)
        flow.read_player.assert_not_called()
        flow.mouse.click_box.assert_called_once()

    def test_crop_cannot_confirm_start_without_identity(self):
        helper=start_tests.StartTransitionTests();missing=helper.frame(False,1,'pause');missing[1].clear()
        flow=helper.flow([helper.frame(),missing]);flow.detector=Mock()
        flow.detector.read_question_marker.return_value=()
        flow.fast_start_poll=True;frame=helper.frame(True,1,'pause')
        flow.read_player=Mock(return_value=(frame[0],frame[2]['A']))
        flow.same_identity_pixels=Mock(return_value=False)
        with self.assertRaisesRegex(RuntimeError,'题号未核验'):
            flow.ensure_listening_started()
        self.assertEqual(flow.observe.call_count,2)
        flow.mouse.click_box.assert_called_once()
