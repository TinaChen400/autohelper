import unittest
from pathlib import Path
from unittest.mock import Mock
import cv2
import numpy as np
from vision import Detector


class LeftBadgeTests(unittest.TestCase):
    def test_actual_left_badge_reads_both_full_ids(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures'/'nov21_left_badge.png'))
        detector=Detector()
        self.assertEqual(dict(detector.read_question_marker(image,fresh=True)),
            {'prompt':'16746361','run':'32546'})
        self.assertTrue(detector.last_marker_consensus)

    def test_conflicting_digit_votes_cannot_be_repaired_from_anchor_text(self):
        detector=object.__new__(Detector)
        detector.ocr=Mock(side_effect=[([['#16746361',.99]],None),([['#16746301',.99]],None),([['#16746361',.99]],None)])
        lines=[(np.array([[354,197],[543,197],[543,215],[354,215]]),
            'Frompt #16746361Bur #32546',.84)]
        self.assertIsNone(detector.badge_digit_consensus(np.full((500,1000,3),255,np.uint8),lines))
