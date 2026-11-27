import json,unittest
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch,Mock
import cv2
from conversation_form_tracking import after_verified_input_ocr,after_verified_input


class OCRReflowTests(unittest.TestCase):
    def setUp(self):
        p=Path(__file__).parent/'fixtures'
        self.before=cv2.imread(str(p/'five_field_ocr_reflow_before.png'))
        self.after=cv2.imread(str(p/'five_field_ocr_reflow_after.png'))
        self.data=json.loads((p/'five_field_ocr_reflow.json').read_text())

    def verify(self,current):
        with patch('conversation_form.checked_screen',return_value=current) as reader:
            result=after_verified_input_ocr(None,self.before,self.data['before'],self.after,self.data['field'])
        reader.assert_called_once()
        return result

    def test_fresh_semantic_read_confirms_unchanged_repainted_controls(self):
        self.assertIsNotNone(self.verify(self.data['after']))

    def test_real_orange_and_outlined_button_repaint_passes_pixel_guard(self):
        self.assertIsNotNone(after_verified_input(self.before,self.data['before'],self.after))

    def test_native_full_form_read_can_recover_a_failed_enlarged_pass(self):
        detector=Mock();detector.rating_lines.return_value=[]
        with patch('conversation_form.checked_screen',side_effect=RuntimeError('enlarged pass incomplete')),\
             patch('conversation_form.observed_screen',return_value=self.data['after']):
            result=after_verified_input_ocr(detector,self.before,self.data['before'],self.after,self.data['field'])
        self.assertIsNotNone(result)

    def test_new_or_missing_required_item_cannot_pass(self):
        changed=deepcopy(self.data['after']);changed['rows'].pop()
        self.assertIsNone(self.verify(changed))

    def test_changed_choice_cannot_pass(self):
        changed=deepcopy(self.data['after']);changed['rows'][0]['selected']='Response A'
        self.assertIsNone(self.verify(changed))

    def test_changed_option_semantics_cannot_pass(self):
        changed=deepcopy(self.data['after']);changed['rows'][0]['options'].pop('Response B')
        self.assertIsNone(self.verify(changed))

    def test_swapped_a_b_button_positions_cannot_pass(self):
        changed=deepcopy(self.data['after']);options=changed['rows'][0]['options']
        options['Response A'],options['Response B']=options['Response B'],options['Response A']
        self.assertIsNone(self.verify(changed))
