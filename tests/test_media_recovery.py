import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import cv2
import numpy as np
from media_recovery import replacement_button,replace_failed_media
from vision import Detector,Target,locate_players


def line(text,x,y,w=200):return (np.array([[x,y],[x+w,y],[x+w,y+20],[x,y+20]]),text,.99)


class MediaRecoveryTests(unittest.TestCase):
    def lines(self):return [line('Media failed to load',30,30),line('Load a new comparison',700,35)]

    def test_actual_media_failed_banner_identifies_explicit_replacement(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/media_failed_banner.png'))
        self.assertEqual(replacement_button(Detector().ui_lines(image)),(1314,40,153,16))

    def test_normal_new_comparison_button_without_failure_is_not_used(self):
        self.assertIsNone(replacement_button([self.lines()[1]]))
        self.assertIsNone(replacement_button([self.lines()[0],line('New Comparison',700,35)]))
        self.assertIsNone(replacement_button([line('Media failed to load',30,400),self.lines()[1]]))

    def test_duplicate_replacement_controls_are_ambiguous(self):
        self.assertIsNone(replacement_button([*self.lines(),line('Load a new comparison',900,35)]))

    def test_clicks_once_then_waits_for_changed_page_without_repeated_votes(self):
        with tempfile.TemporaryDirectory() as temporary:
            image=np.zeros((900,1200,3),np.uint8)
            flow=SimpleNamespace(detector=SimpleNamespace(ui_lines=Mock(return_value=self.lines())),
                mouse=Mock(),status=Mock(),log=Mock(),directory=Path(temporary),hwnd=1,
                grab=Mock(return_value=(image,None)))
            flow.mouse.click_box.side_effect=lambda *a,**k:k['before_press']()
            with patch('media_recovery.time.monotonic',return_value=100):
                self.assertTrue(replace_failed_media(flow,image))
                self.assertFalse(replace_failed_media(flow,image))
            flow.mouse.click_box.assert_called_once()
            self.assertFalse(flow.log.call_args.kwargs['rated_unavailable_media'])

    def test_changed_failure_page_is_rechecked_before_press(self):
        with tempfile.TemporaryDirectory() as temporary:
            image=np.zeros((900,1200,3),np.uint8)
            flow=SimpleNamespace(detector=SimpleNamespace(ui_lines=Mock(side_effect=[self.lines(),[]])),
                mouse=Mock(),status=Mock(),log=Mock(),directory=Path(temporary),hwnd=1,
                grab=Mock(return_value=(image,None)))
            flow.mouse.click_box.side_effect=lambda *a,**k:k['before_press']()
            with self.assertRaises(RuntimeError):replace_failed_media(flow,image)
            flow.log.assert_not_called()

    def test_initial_player_search_replaces_bad_media_before_trying_new_players(self):
        image=np.zeros((900,1200,3),np.uint8)
        targets={n:Target(n,(100+i*300,100,100,20),(100+i*300,300,30,30),'idle',.99)
                 for i,n in enumerate(('Input','A','B'))}
        detector=SimpleNamespace(detect=Mock(side_effect=[({'Input':targets['Input']},[],0),(targets,[],0)]))
        callback=Mock(return_value=True);mouse=Mock()
        result=locate_players(detector,lambda:image,mouse,Mock(),recover_media=callback)
        self.assertEqual(set(result[1]),{'Input','A','B'})
        callback.assert_called_once();mouse.scroll.assert_not_called()

    def test_submit_wait_can_replace_unavailable_next_page_without_resubmitting(self):
        from integrated_app import RecordedWorkflow
        flow=object.__new__(RecordedWorkflow)
        flow.question_marker=(('prompt','1'),('run','5'))
        flow.mouse=Mock();flow.status=Mock();flow.log=Mock();flow.hwnd=1
        flow.comparison_record=Mock(data={});flow.save_completion_timing=Mock()
        image=np.zeros((20,20,3),np.uint8);flow.grab=Mock(return_value=(image,None))
        flow.detector=SimpleNamespace(read_question_marker=Mock(side_effect=[(('prompt','2'),('run','5')),
            (('prompt','3'),('run','5')),(('prompt','3'),('run','5'))]),
            detect=Mock(side_effect=[({},[],0),({'A':Mock(),'B':Mock()},[],0)]))
        flow.replace_failed_media=Mock(return_value=True)
        with patch('integrated_app.time.monotonic',side_effect=range(40)):
            flow.wait_for_next_question()
        flow.replace_failed_media.assert_called_once()
        flow.mouse.click_box.assert_not_called()
        flow.save_completion_timing.assert_called_once_with(refresh_complete=True)


if __name__=='__main__':unittest.main()
