import json, os, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import cv2
import numpy as np
from v2_fill import current_row, acknowledge_choice, bound_row
from v2_selection import refresh
from v2_geometry import contour_bounds

ROOT=Path(__file__).parent/'fixtures/dec07_v2_hover_selection'

class Dec07HoverTests(unittest.TestCase):
 def frames(self, attempt):
  row=json.loads((ROOT/'evidence.json').read_text())['row']
  a=cv2.imread(str(ROOT/f'{attempt}_before_fill.png'))
  b=cv2.imread(str(ROOT/f'{attempt}_v2_stop.png'))
  return a,b,refresh(a,[row])[0]

 def test_hover_tooltip_keeps_verified_row_without_ocr(self):
  a,b,row=self.frames(1)
  detector=SimpleNamespace(rating_lines=Mock(side_effect=AssertionError('unexpected OCR')))
  result=current_row(detector,b,(a,row))
  self.assertEqual(result['selection_state'],'none')
  detector.rating_lines.assert_not_called()

 def test_actual_selected_b_is_acknowledged_without_second_click(self):
  a,b,row=self.frames(2)
  mouse=Mock();detector=SimpleNamespace(rating_lines=Mock(side_effect=AssertionError('unexpected OCR')))
  _,result,ok=acknowledge_choice(detector,lambda:b,mouse,(a,row),'B')
  self.assertTrue(ok);self.assertEqual(result['selected'],'Response B')
  mouse.click_box.assert_not_called();mouse.wait_observation.assert_not_called()

 def test_blank_or_displaced_page_never_reuses_coordinates(self):
  a,b,row=self.frames(1)
  self.assertIsNone(bound_row(np.full_like(a,255),(a,row)))
  self.assertIsNone(bound_row(np.roll(b,20,axis=0),(a,row)))

 def test_saved_pixels_continue_through_choice_to_rationale_callback(self):
  from v2_fill import fill
  a,b,row=self.frames(2);state={'frame':a}
  screen={'rows':[row],'overall_only':True}
  detector=SimpleNamespace(rating_lines=Mock(side_effect=AssertionError('unexpected OCR')))
  mouse=Mock();ready=Mock(return_value=None)
  def click(box,shape,**kwargs):
   kwargs['before_press']();state['frame']=b
  mouse.click_box.side_effect=click
  with patch('v2_fill.fresh_form',return_value=screen),patch('v2_fill.record'):
   message=fill(detector,lambda:state['frame'],mouse,(a,screen),{'overall':'B'},Mock(),
                submit=False,before_ready=ready,diagnostics=None)
  self.assertIn('未授权提交',message);self.assertEqual(mouse.click_box.call_count,1)
  ready.assert_called_once();detector.rating_lines.assert_not_called()

 def test_numpy_bounds_match_all_real_contours_and_bypass_native_conversion(self):
  from rating_reader import enclosed_form_boxes
  _,image,_=self.frames(2)
  contours,_=cv2.findContours(cv2.Canny(image,8,30),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
  self.assertGreater(len(contours),1000)
  for contour in contours:self.assertEqual(contour_bounds(contour),cv2.boundingRect(contour))
  with patch.dict(os.environ,AUTOHELPER_WORKFLOW_V2='1'),patch('cv2.boundingRect',side_effect=AssertionError('native conversion')):
   self.assertTrue(enclosed_form_boxes(image))

 def test_invalid_contours_stop_with_actionable_error(self):
  for contour in [np.empty((0,1,2),np.int32),np.ones((3,1,2),np.float64),np.ones((2,3),np.int32)]:
   with self.assertRaisesRegex(RuntimeError,'轮廓数据无效'):contour_bounds(contour)

 def test_exact_non_v2_geometry_history_audit_rejects_other_changes(self):
  import hashlib
  from v2_ui_evidence_audit import prior_rating_hash_matches
  source=(Path(__file__).resolve().parents[1]/'rating_reader.py').read_text(encoding='utf-8')
  expected='f20f16ca6a303735cd9036ff49e9b00728cbe491ae2384ac4c6d21c4d1e17c37'
  self.assertTrue(prior_rating_hash_matches(source,expected))
  self.assertFalse(prior_rating_hash_matches(source+'\n# unrelated edit\n',expected))
