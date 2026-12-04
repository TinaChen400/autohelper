import unittest
from unittest.mock import Mock
import numpy as np
from player_control_crop import read


class ControlCropTests(unittest.TestCase):
    def test_waveform_is_excluded_and_boxes_return_to_native_coordinates(self):
        image=np.full((600,800,3),255,np.uint8)
        image[140:380]=17
        player={'header':(100,100,100,20),'button':(100,400,55,20)}
        detector=Mock()
        def recognize(crop):
            self.assertFalse(np.any(np.all(crop==17,axis=2)))
            self.assertLess(crop.shape[0],200)
            return [(np.array([[20,12],[100,12],[100,32],[20,32]]),'Conversation A',.99),
                    (np.array([[20,112],[80,112],[80,132],[20,132]]),'Play A',.99)]
        detector.ui_lines.side_effect=recognize
        lines=read(detector,image,player)
        self.assertEqual(tuple(lines[0][0][0]),(100,100))
        self.assertEqual(tuple(lines[1][0][0]),(100,400))

    def test_overlapping_native_rows_keep_existing_reader(self):
        detector=Mock()
        self.assertIsNone(read(detector,np.zeros((100,200,3),np.uint8),
                              {'header':(10,10,50,20),'button':(10,28,50,20)}))
        detector.ui_lines.assert_not_called()
