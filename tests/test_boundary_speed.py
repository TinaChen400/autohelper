import unittest
from unittest.mock import Mock, patch
import numpy as np
from integrated_app import RecordedWorkflow
from rating_reader import read_rating_screen
from types import SimpleNamespace


class BoundarySpeedTests(unittest.TestCase):
    def test_loading_controls_are_reobserved_before_full_page_fallback(self):
        flow=self.flow();image=np.zeros((40,80,3),np.uint8)
        flow.grab=Mock(return_value=(image,None))
        flow.detector.fast_transition_players=True
        flow.detector.transition_players=Mock(side_effect=[({},[],0),({},[],0),({'A':Mock(),'B':Mock()},[],0)])
        with patch('integrated_app.time.monotonic',side_effect=range(80)):
            flow.wait_for_next_question()
        self.assertEqual(flow.detector.transition_players.call_count,3)
        flow.detector.detect.assert_not_called()
        flow.mouse.scroll.assert_called_once_with(image.shape,down=True,notches=2)

    def test_quick_navigation_keeps_each_wheel_notch_and_settle_wait(self):
        from human_mouse import HumanMouse
        mouse=object.__new__(HumanMouse)
        mouse.move=Mock();mouse.check=Mock();mouse.wait=Mock();mouse.rng=Mock()
        mouse.rng.uniform.return_value=.08;mouse.rng.randint.return_value=3
        with patch('human_mouse.u') as api:
            HumanMouse.scroll(mouse,(100,200,3),down=False,notches=6,quick=True)
        self.assertEqual(api.mouse_event.call_count,6)
        self.assertEqual(mouse.check.call_count,6)
        self.assertEqual(mouse.wait.call_count,7)
        self.assertTrue(mouse.move.call_args.kwargs['quick'])

    def flow(self):
        flow=object.__new__(RecordedWorkflow)
        flow.question_marker=(('prompt','123456'),('run','25129'))
        flow.mouse=Mock();flow.status=Mock();flow.log=Mock();flow.hwnd=1
        flow.comparison_record=Mock(data={});flow.save_completion_timing=Mock()
        flow.detector=SimpleNamespace(read_question_marker=Mock(return_value=(('prompt','670954'),('run','25129'))),
            detect=Mock(return_value=({'A':Mock(),'B':Mock()},[],None)),
            last_marker_lines=[(np.array([[2,2],[12,2],[12,5],[2,5]]),'Prompt #670954 Run #25129',.99)])
        return flow

    def test_exact_current_header_avoids_repeated_ocr_after_player_verification(self):
        flow=self.flow();image=np.zeros((40,80,3),np.uint8)
        flow.grab=Mock(return_value=(image,None))
        with patch('integrated_app.time.monotonic',side_effect=range(40)):
            flow.wait_for_next_question()
        flow.detector.read_question_marker.assert_called_once()
        flow.detector.detect.assert_called_once()
        flow.mouse.click_box.assert_not_called()

    def test_changed_header_pixels_require_current_ocr(self):
        flow=self.flow();image=np.zeros((40,80,3),np.uint8)
        changed=image.copy();changed[3,3]=255
        flow.grab=Mock(side_effect=[(image,None),(changed,None),(changed,None)])
        with patch('integrated_app.time.monotonic',side_effect=range(40)):
            flow.wait_for_next_question()
        self.assertEqual(flow.detector.read_question_marker.call_count,2)

    def test_incomplete_focused_form_falls_back_to_full_native_frame(self):
        image=np.zeros((200,400,3),np.uint8)
        detector=SimpleNamespace(focused_form_ocr=True,fast_ui_ocr=True,rating_lines=Mock(return_value=[]))
        with patch('rating_reader.enclosed_form_boxes',return_value=[(30,50,330,100)]), \
             patch('rating_reader.selected_button_lines',return_value=[]):
            result=read_rating_screen(detector,image)
        self.assertIsNone(result['form_schema'])
        self.assertEqual(detector.rating_lines.call_count,2)
        self.assertTrue(np.array_equal(detector.rating_lines.call_args.args[0],
            np.zeros_like(detector.rating_lines.call_args.args[0])))
