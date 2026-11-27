import unittest
from unittest.mock import patch
import cv2
import numpy as np
from rating_reader import submit_enabled


class SubmitBackgroundTests(unittest.TestCase):
    def image(self,color):
        image=np.full((100,220,3),255,np.uint8)
        image[29:61,48:152]=color
        cv2.putText(image,'Submit',(57,50),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
        return image

    def test_tall_label_box_does_not_include_white_footer_in_background(self):
        # Native screenshot had a 22px OCR box inside a 32px button.
        with patch('rating_reader.button_region',return_value=None):
            self.assertTrue(submit_enabled(self.image((24,24,36)),[(57,34,86,22)]))

    def test_disabled_gray_submit_stays_disabled(self):
        with patch('rating_reader.button_region',return_value=None):
            self.assertFalse(submit_enabled(self.image((155,155,155)),[(57,34,86,22)]))
