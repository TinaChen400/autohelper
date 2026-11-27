from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import cv2
import numpy as np
from integrated_app import RecordedWorkflow
from vision import Detector


class LongPageTests(unittest.TestCase):
    def flow(self,markers=None):
        flow=object.__new__(RecordedWorkflow)
        flow.question_marker=(('prompt','670187'),('run','25481'))
        flow.mouse=Mock();flow.status=Mock();flow.log=Mock();flow.hwnd=1
        flow.comparison_record=Mock(data={});flow.save_completion_timing=Mock()
        flow.waiting_cursor_step=Mock();flow.replace_failed_media=Mock(return_value=False)
        image=np.zeros((80,160,3),np.uint8)
        flow.grab=Mock(return_value=(image,None))
        new=(('prompt','670492'),('run','26127'))
        reader=Mock(side_effect=markers) if markers else Mock(return_value=new)
        flow.detector=SimpleNamespace(read_question_marker=reader,fast_transition_players=True,
            transition_players=Mock(return_value=({'Input':Mock(),'A':Mock()},[],0)),
            detect=Mock(return_value=({'Input':Mock(),'A':Mock()},[],0)),last_marker_lines=[])
        return flow,image

    def test_new_header_and_hidden_b_scroll_down_then_verify_visible_controls(self):
        flow,image=self.flow()
        flow.detector.transition_players.side_effect=[({'A':Mock()},[],0),({'A':Mock()},[],0),({'A':Mock(),'B':Mock()},[],0)]
        with patch('integrated_app.time.monotonic',side_effect=range(100)):
            flow.wait_for_next_question()
        flow.mouse.scroll.assert_called_once_with(image.shape,down=True,notches=2)
        flow.mouse.click_box.assert_not_called()
        flow.comparison_record.update.assert_called_once()

    def test_hidden_b_never_causes_unbounded_or_upward_scrolls(self):
        flow,image=self.flow()
        with patch('integrated_app.time.monotonic',side_effect=range(300)):
            with self.assertRaisesRegex(RuntimeError,'下滚定位已到上限'):flow.wait_for_next_question()
        self.assertEqual(flow.mouse.scroll.call_count,4)
        self.assertTrue(all(call.kwargs=={'down':True,'notches':2} for call in flow.mouse.scroll.call_args_list))
        flow.comparison_record.update.assert_not_called()
        flow.mouse.click_box.assert_not_called()

    def test_lost_header_after_downscroll_is_not_guessed_or_scrolled_back(self):
        new=(('prompt','670492'),('run','26127'))
        flow,image=self.flow([new,new,()])
        with patch('integrated_app.time.monotonic',side_effect=range(100)):
            with self.assertRaisesRegex(RuntimeError,'移出视野'):flow.wait_for_next_question()
        flow.mouse.scroll.assert_called_once_with(image.shape,down=True,notches=2)
        flow.comparison_record.update.assert_not_called()

    def test_actual_shared_bar_frame_does_not_invent_hidden_b(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/long_page_shared_bar_oct22.png'))
        targets,_,_=Detector().transition_players(image,fallback=False)
        self.assertNotIn('B',targets)
