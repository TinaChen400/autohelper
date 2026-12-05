import unittest,cv2,numpy as np
from pathlib import Path
from v2_scrollbar import bottom_evidence

class ScrollbarTests(unittest.TestCase):
    def test_deferred_form_cannot_accept_missing_rationale(self):
        from v2_fast_start import retain_actual_form
        from types import SimpleNamespace
        flow=SimpleNamespace(v2_scan_report={'fast_start':True})
        with self.assertRaises(RuntimeError):retain_actual_form(flow,None,{'overall_only':True,'rationale_required':False})

    def test_specific_faster_observation_is_not_rejected_by_local_vocabulary(self):
        from v2_reason_style import valid
        self.assertTrue(valid('Both sound energetic and instructional. B is slightly faster.'))
        self.assertFalse(valid(''))
        self.assertFalse(valid('I prefer A because it sounds more natural and consistent.'))
    def test_actual_first_down_view_already_has_thumb_at_bottom_but_top_does_not(self):
        folder=Path(__file__).parent/'fixtures/dec05_v2_fast_structure'
        self.assertIsNone(bottom_evidence(cv2.imread(str(folder/'v2_page_00_top.png'))))
        image=cv2.imread(str(folder/'v2_page_01_middle.png'))
        result=bottom_evidence(image);self.assertIsNotNone(result);self.assertEqual(result['bottom_gap'],17)
        x,y,w,h=result['thumb'];image[y:y+h,x:x+w]=255
        self.assertIsNone(bottom_evidence(image))
        self.assertIsNone(bottom_evidence(np.full_like(image,255)))
