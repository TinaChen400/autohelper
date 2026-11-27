import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
from vision import Detector
from rating_reader import refine_rating_options
from rating_reader import option_name


class OptionLabelOCRTests(unittest.TestCase):
    def test_real_missing_controls_recovered_from_bordered_buttons(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures'/'nov21_rating_missing_controls.png'))
        with patch('rating_reader.enclosed_form_boxes',return_value=[]):
            rows=refine_rating_options(Detector(),image,[],['pronunciation','naturalness','overall'])
        by_key={row['key']:row for row in rows}
        self.assertEqual(set(by_key),{'pronunciation','naturalness','overall'})
        for key,row in by_key.items():
            self.assertIn('Response A',row['options'])
            self.assertIn('Response B',row['options'])
            self.assertGreater(row['options']['Response B'][0],row['options']['Response A'][0])
        self.assertIn('Both Good',by_key['pronunciation']['options'])

    def test_observed_both_bad_glyph_error_is_narrow(self):
        self.assertEqual(option_name('Both Ead'),'Both Bad')
        self.assertEqual(option_name('Both Good'),'Both Good')
        self.assertIsNone(option_name('Both Evil'))
        self.assertIsNone(option_name('Both Ead Choice'))
