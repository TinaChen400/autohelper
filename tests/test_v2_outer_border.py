import json,hashlib,unittest
from pathlib import Path
import cv2,numpy as np
from rating_reader import refresh_selections
from v2_selection import refresh,clear_outer_surface

class OuterBorderTests(unittest.TestCase):
 def setUp(self):
  folder=Path(__file__).parent/'fixtures/dec06_v2_blank_outer_border'
  self.proof=json.loads((folder/'evidence.json').read_text(encoding='utf-8'))
  self.assertEqual(hashlib.sha256((folder/'before_fill.png').read_bytes()).hexdigest(),self.proof['sha256'])
  self.image=cv2.imread(str(folder/'before_fill.png'));self.row=self.proof['rows'][0]
 def test_original_actual_failure_and_outer_border_recovery(self):
  self.assertEqual(refresh_selections(self.image,[self.row])[0]['selection_state'],'ambiguous')
  row=refresh(self.image,[self.row])[0]
  self.assertEqual(row['selection_state'],'none');self.assertIsNone(row['selected'])
  proof=row['selection_evidence']['Response A']
  self.assertTrue(proof['v2_outer_border_verified']);self.assertEqual(tuple(proof['button_box']),(1321,914,111,30))
 def test_filled_a_is_never_cleared(self):
  cv2.rectangle(self.image,(1321,914),(1431,943),(210,102,35),-1)
  row=refresh(self.image,[self.row])[0]
  self.assertEqual(row['selection_state'],'selected');self.assertEqual(row['selected'],'Response A')
 def test_blank_surface_without_actual_border_is_not_recovered(self):
  self.image[:]=255
  self.assertIsNone(clear_outer_surface(self.image,self.row['options']['Response A'],self.row['selection_evidence']))
 def test_missing_peer_evidence_does_not_infer_button_size(self):
  self.assertIsNone(clear_outer_surface(self.image,self.row['options']['Response A'],{'A':{'state':'unknown'}}))
 def test_actual_hover_uses_same_row_pixels_without_ocr(self):
  from v2_fill import current_row
  from types import SimpleNamespace
  from unittest.mock import Mock
  folder=Path(__file__).parent/'fixtures/dec06_v2_blank_outer_border'
  hovered=cv2.imread(str(folder/'hover_before_press.png'))
  proof=json.loads((folder/'hover_evidence.json').read_text())
  self.assertEqual(hashlib.sha256((folder/'hover_before_press.png').read_bytes()).hexdigest(),proof['sha256'])
  reference=(self.image,refresh(self.image,[self.row])[0]);detector=SimpleNamespace(rating_lines=Mock(side_effect=AssertionError('Must not rerun whole-page OCR')))
  result=current_row(detector,hovered,reference)
  self.assertEqual(result['selection_state'],'none');detector.rating_lines.assert_not_called()
 def test_bound_row_rejects_motion_and_missing_label(self):
  from v2_fill import bound_row
  reference=(self.image.copy(),refresh(self.image,[self.row])[0])
  self.assertIsNone(bound_row(np.roll(self.image,25,axis=0),reference))
  self.image[:]=255;self.assertIsNone(bound_row(self.image,reference))
 def test_bound_row_observes_real_selected_surface_not_previous_empty_state(self):
  from v2_fill import bound_row
  reference=(self.image.copy(),refresh(self.image,[self.row])[0])
  cv2.rectangle(self.image,(1321,914),(1431,943),(210,102,35),-1)
  result=bound_row(self.image,reference)
  self.assertIsNotNone(result);self.assertEqual(result['selected'],'Response A')
 def test_real_selected_a_after_layout_change_uses_color_component_not_cursor_extent(self):
  folder=Path(__file__).parent/'fixtures/dec06_v2_blank_outer_border'
  proof=json.loads((folder/'selected_evidence.json').read_text())
  path=folder/'selected_after_layout.png';self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),proof['sha256'])
  image=cv2.imread(str(path));row=refresh(image,[proof['row']])[0]
  self.assertEqual(row['selection_state'],'selected');self.assertEqual(row['selected'],'Response A')
  self.assertTrue(row['selection_evidence']['Response A']['v2_actual_colored_component'])
 def test_moved_selected_card_is_reread_once_instead_of_reusing_old_coordinates(self):
  from v2_fill import current_row
  from types import SimpleNamespace
  from unittest.mock import Mock,patch
  folder=Path(__file__).parent/'fixtures/dec06_v2_blank_outer_border'
  proof=json.loads((folder/'selected_evidence.json').read_text())
  selected=cv2.imread(str(folder/'selected_after_layout.png'))
  detector=SimpleNamespace(rating_lines=Mock(return_value=[]))
  reference=(self.image,refresh(self.image,[self.row])[0])
  with patch('v2_fill.fresh_form',return_value={'rows':[proof['row']]}) as read_card:
   row=current_row(detector,selected,reference)
  read_card.assert_called_once();self.assertEqual(row['selected'],'Response A')
  self.assertEqual(row['label_box'][1],810)
