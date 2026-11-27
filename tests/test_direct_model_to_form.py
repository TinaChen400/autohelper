import threading
import unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace
from integrated_app import RecordedWorkflow
from remote_ratings import RemoteRatingObserver


class DirectModelToFormTests(unittest.TestCase):
    def test_direct_reason_typing_removes_artificial_character_delays(self):
        import random
        from human_mouse import english_typing_plan
        text='Compared with A, B has a more natural pace and smoother delivery overall.'
        lead,plan=english_typing_plan(text,random.Random(1),quick=True)
        slow_lead,slow_plan=english_typing_plan(text,random.Random(1))
        self.assertEqual(lead,0)
        self.assertEqual(len(plan),len(text))
        self.assertEqual(set(plan),{(.005,.010)})
        self.assertLess(sum(a+b for a,b in plan),4)
        self.assertGreater(slow_lead+sum(a+b for a,b in slow_plan),20)

    def test_actual_completed_form_is_available_before_optional_replay_relocks_it(self):
        from pathlib import Path
        import cv2
        from vision import Detector
        from rating_reader import read_rating_screen
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov24_1223_unlocked_form.png'))
        screen=read_rating_screen(Detector(),image)
        self.assertEqual(screen['form_schema']['required_keys'],['overall'])
        self.assertTrue(screen['form_schema']['rationale_required'])
        self.assertEqual(set(screen['rows'][0]['options']),{'Response A','Response B'})

    def test_waiting_and_completed_capture_never_restart_players_or_move_mouse(self):
        flow=object.__new__(RecordedWorkflow)
        flow.mouse=Mock()
        flow.opening_previews()
        flow.recovery_wait_step()
        flow.playback_guidance(None,{},0)
        with flow.recognition_wait():pass
        self.assertEqual(flow.mouse.mock_calls,[])

    def test_busy_read_only_observer_does_not_block_recovery(self):
        flow=object.__new__(RecordedWorkflow)
        old=SimpleNamespace(stopped=threading.Event(),thread=Mock(),input_thread=Mock())
        old.thread.is_alive.return_value=True
        flow.rating_observer=old
        flow.stop_recovery_observers()
        self.assertTrue(old.stopped.is_set())
        self.assertIsNone(flow.rating_observer)
        old.thread.join.assert_not_called()

    def test_cancelled_ocr_result_is_discarded(self):
        import numpy as np
        flow=SimpleNamespace(audio_folder=__import__('pathlib').Path('.'),event=threading.Event(),
            hwnd=1,comparison_record=Mock(),remote_status='',grab=Mock(return_value=(np.zeros((10,10,3),np.uint8),(0,0,10,10))))
        observer=RemoteRatingObserver(flow,{'rows':[],'submit_boxes':[]},np.ones((10,10,3),np.uint8),{})
        observer.detector=Mock()
        def slow_ocr(*args):
            observer.stopped.set()
            return {'rows':[],'submit_boxes':[]}
        with patch('remote_ratings.same_layout',return_value=False),patch('remote_ratings.read_rating_screen',side_effect=slow_ocr):
            observer.run()
        flow.comparison_record.update.assert_not_called()
        flow.comparison_record.save_remote.assert_not_called()
