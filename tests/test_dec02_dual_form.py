import unittest
from pathlib import Path
import cv2


class ExistingDualFormTests(unittest.TestCase):
    def test_user_dual_form_retains_distinct_choices_and_is_not_five_level(self):
        from vision import Detector
        from rating_reader import read_rating_screen
        from reference_delivery import task_profile
        detector=Detector()
        image=cv2.imread(str(Path(__file__).parent/'fixtures/dec02_dual_naturalness_overall/form.png'))
        screen=read_rating_screen(detector,image)
        rows={row['key']:row for row in screen['rows']}
        self.assertEqual(set(rows),{'naturalness','overall'})
        self.assertEqual(rows['naturalness']['selected'],'Response A')
        self.assertEqual(rows['overall']['selected'],'Response B')
        # The actual rating labels distinguish this from a five-level task;
        # decoding both long artist biographies adds no classification proof.
        self.assertIsNone(task_profile(detector.rating_lines(image)))


if __name__=='__main__':unittest.main()
