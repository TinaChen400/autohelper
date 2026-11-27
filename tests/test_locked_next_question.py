from pathlib import Path
import unittest
import cv2
import numpy as np
from vision import Detector,isolated_response_title,disabled_player_surface
from unittest.mock import Mock

class LockedNextQuestionTests(unittest.TestCase):
    def test_locked_titles_fast_path_does_not_need_full_page_ocr(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/transition_slow_670274.jpg'))
        detector=Detector();detector.detect=Mock(side_effect=AssertionError('full page fallback'))
        targets,_,_=detector.transition_players(image)
        self.assertTrue({'A','B'}<=targets.keys())
        self.assertEqual(targets['B'].state,'locked')

    def test_submission_boundary_verifies_current_locked_titles_and_controls(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/next_locked_671085.jpg'))
        targets,issues,_=Detector().transition_players(image)
        self.assertTrue({'A','B'}<=targets.keys(),issues)
        self.assertEqual(targets['A'].state,'locked')
        self.assertEqual(targets['B'].state,'locked')

    def test_actual_failed_next_page_detects_both_disabled_responses(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/next_locked_671085.jpg'))
        targets,issues,_=Detector().detect(image)
        self.assertEqual(set(targets),{'Input','A','B'},issues)
        self.assertEqual(targets['A'].state,'locked')
        self.assertEqual(targets['B'].state,'locked')
        self.assertNotEqual(targets['A'].button,targets['B'].button)

    def test_word_confusion_never_guesses_the_response_letter(self):
        for text,name in [('Rosponse A e','A'),('Rosponse B e','B'),('Response A','A'),('B Response B','B')]:
            self.assertEqual(isolated_response_title(text),name)
        for text in ('2 Response A','A Response B','Response 8','Response','Response A Play Inputs first'):
            self.assertIsNone(isolated_response_title(text))

    def test_gray_button_without_disabled_hint_is_not_enough(self):
        image=np.full((300,600,3),200,np.uint8)
        self.assertFalse(disabled_player_surface(image,(20,240,24,24)))
