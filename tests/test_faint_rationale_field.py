import json,unittest
from pathlib import Path
import cv2
from unittest.mock import Mock
from conversation_rationale import locate


class FaintRationaleFieldTests(unittest.TestCase):
    def test_observed_charactars_spelling_keeps_literal_numeric_limit(self):
        from conversation_form import rationale_minimum
        self.assertEqual(rationale_minimum('minimum 50 charactars'),50)
        self.assertEqual(rationale_minimum('minimum 100 charactars'),100)
        self.assertIsNone(rationale_minimum('minimum fifty charactars'))

    def setUp(self):
        root=Path(__file__).parent/'fixtures'
        self.image=cv2.imread(str(root/'faint_rationale_textarea.png'))
        self.lines=json.loads((root/'faint_rationale_textarea.json').read_text())

    def test_faint_but_complete_border_is_located(self):
        self.assertEqual(locate(self.lines,self.image),(789,774,947,96))

    def test_stray_ocr_punctuation_does_not_change_the_integer_minimum(self):
        from conversation_form import rationale_minimum
        self.lines[0][1]='Rationale for Overall Preference (minimum 50. characters)'
        self.assertEqual(locate(self.lines,self.image),(789,774,947,96))
        self.assertEqual(rationale_minimum('minimum 50, characters'),50)
        self.assertIsNone(rationale_minimum('minimum 50.5 characters'))

    def test_missing_side_does_not_become_a_guessed_rectangle(self):
        self.image[765:876,783:803]=255
        with self.assertRaises(RuntimeError):locate(self.lines,self.image)

    def test_unread_length_requirement_is_still_rejected(self):
        self.lines[0][1]='Rationale for Overall Preference'
        with self.assertRaises(RuntimeError):locate(self.lines,self.image)

    def test_native_same_heading_recovers_faint_minimum(self):
        native=[list(row) for row in self.lines]
        self.lines[0][1]='Rationale for Overall Preference'
        detector=Mock();detector.rating_lines.return_value=native
        self.assertEqual(locate(self.lines,self.image,detector),(789,774,947,96))
        detector.ui_lines.assert_not_called()
