import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
from vision import Detector


class StartupMarkerBadgeTests(unittest.TestCase):
    def test_real_missing_prompt_letters_need_only_local_badge_not_full_page(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov24_1244_marker_badge.png'))
        detector=Detector()
        with patch.object(detector,'question_marker_lines',side_effect=AssertionError('must not scan entire page')):
            marker=detector.read_question_marker(image,fresh=True)
        self.assertEqual(dict(marker),{'prompt':'16746378','run':'32922'})
        self.assertTrue(detector.last_marker_consensus)

