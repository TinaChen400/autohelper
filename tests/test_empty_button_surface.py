from pathlib import Path
import json
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from rating_reader import selected_state


class EmptyButtonSurfaceTests(unittest.TestCase):
    def test_text_mask_covering_entire_interior_does_not_hide_clear_white_button(self):
        image=np.full((36,80,3),255,np.uint8)
        with patch('rating_reader.button_region',return_value=(4,4,72,28)):
            choice,state,evidence=selected_state(image,{'Both Good':(7,7,66,22)})
        self.assertIsNone(choice);self.assertEqual(state,'none')
        self.assertEqual(evidence['Both Good']['state'],'clear')

    def test_actual_unselected_white_and_selected_gray_buttons_survive_wide_ocr(self):
        for name,expected in (('unselected','none'),('selected','selected')):
            with self.subTest(name=name):
                image=cv2.imread(str(Path(__file__).parent/f'fixtures/gray_button_wide_ocr_{name}.png'))
                self.assertIsNotNone(image)
                with patch('rating_reader.button_region',return_value=(4,4,72,28)):
                    choice,state,evidence=selected_state(image,{'Both Good':(8,8,66,20)})
                self.assertEqual(state,expected,evidence)

    def test_unclear_surface_still_prevents_clicks(self):
        image=np.empty((36,80,3),np.uint8);image[:]=(195,235,245)
        with patch('rating_reader.button_region',return_value=(4,4,72,28)):
            self.assertEqual(selected_state(image,{'Both Good':(7,7,66,22)})[1],'ambiguous')

    def test_actual_compressed_empty_row_is_clear_even_with_tinted_outline(self):
        folder=Path(__file__).parent/'fixtures'
        image=cv2.imread(str(folder/'empty_row_compressed.png'))
        options=json.loads((folder/'empty_row_compressed.json').read_text())
        choice,state,evidence=selected_state(image,options)
        self.assertIsNone(choice);self.assertEqual(state,'none',evidence)

    def test_actual_selected_gray_row_is_not_blocked_by_bright_pastel_empty_neighbor(self):
        folder=Path(__file__).parent/'fixtures'
        image=cv2.imread(str(folder/'selected_quality_pastel_empty_neighbor.png'))
        options=json.loads((folder/'selected_quality_pastel_empty_neighbor.json').read_text())
        choice,state,evidence=selected_state(image,options)
        self.assertEqual((choice,state),('Both Good','selected'),evidence)
        self.assertEqual(evidence['Response A']['state'],'clear')

    def test_partially_painted_blue_or_gray_is_not_mistaken_for_empty_surface(self):
        for color in ((240,150,40),(190,190,190)):
            image=np.full((36,80,3),255,np.uint8)
            image[:,40:]=color
            with self.subTest(color=color),patch('rating_reader.button_region',return_value=(4,4,72,28)):
                self.assertEqual(selected_state(image,{'Both Good':(7,7,66,22)})[1],'ambiguous')
