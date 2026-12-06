import unittest,tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
from v2_result_form import header_view,retain_navigation,return_to_form

class ResultFormTests(unittest.TestCase):
 def flow(self):
  identity=(('prompt','16453709'),('run','35387'));image=np.zeros((100,220,3),np.uint8)
  image[10:25,20:200]=np.random.default_rng(42).integers(0,255,(15,180,3),dtype=np.uint8)
  proof=[(np.array([[20,10],[200,10],[200,25],[20,25]]),'Prompt #16453709 Run #35387',.99)]
  f=SimpleNamespace(identity=identity,mouse=Mock(),detector=Mock(),log=Mock(),hwnd=1,v2_result_handoff=True,
   grab=Mock(return_value=(image.copy(),)),scroll_page=Mock(),v2_fast_identity_reference={
   'identity':identity,'shape':image.shape,'box':(20,10,200,25),'pixels':image[10:25,20:200].copy(),'lines':proof})
  return f,image
 def screen(self):return {'overall_only':True,'rationale_required':True,'rows':[{'key':'overall','options':{n:(1,2,3,4) for n in ('Response A','Response B','Both Good','Both Bad')}}]}
 def test_exact_badge_needs_no_whole_page_or_gpu_ocr(self):
  f,image=self.flow()
  with patch('v2_badge_reader.native_text',side_effect=AssertionError('no OCR needed')):
   view=header_view(f)
  self.assertIsNotNone(view);self.assertEqual(len(view[1]),1)
  f.detector.ui_lines.assert_not_called()
 def test_changed_badge_requires_two_scale_read_and_new_question_stops(self):
  f,image=self.flow();image[11,22]=0;f.grab.return_value=(image,)
  with patch('v2_badge_reader.native_text',return_value=((('prompt','16453710'),('run','35387')),[],[])):
   with self.assertRaisesRegex(RuntimeError,'题号已变化'):header_view(f)
  with patch('v2_badge_reader.native_text',return_value=((),[],[])):
   self.assertIsNone(header_view(f))
 def test_one_observed_scroll_then_actual_complete_form_read(self):
  f,image=self.flow();f.v2_verified_form_scroll={'identity':dict(f.identity),'notches':6};screen=self.screen()
  with patch('v2_form_binding.read',return_value=screen) as read:
   got=return_to_form(f,(image,self.screen()),image,0)
  self.assertEqual(f.scroll_page.call_count,1);self.assertEqual(f.scroll_page.call_args.kwargs,{'down':True,'notches':6})
  self.assertIs(got[1],screen);read.assert_called_once()
 def test_wrong_type_and_missing_rationale_never_use_shortcut(self):
  f,image=self.flow()
  for bad in ({'rows':[]},dict(self.screen(),rationale_required=False)):
   self.assertIsNone(return_to_form(f,(image,bad),image,0))
  f.scroll_page.assert_not_called()
 def test_unverified_form_after_jump_keeps_failure_not_cached_coordinates(self):
  from v2_form_binding import reuse_current
  f,image=self.flow();old=(image,self.screen());f.prefetched_form=old
  with patch('v2_form_binding.read',side_effect=RuntimeError('actual form incomplete')):
   self.assertIsNone(reuse_current(f,old,image,0))
  self.assertIs(f.prefetched_form,old)
 def test_retained_navigation_is_bound_to_current_question(self):
  f,image=self.flow();f.v2_form_scroll_scope={'identity':dict(f.identity),'notches':6};retain_navigation(f)
  self.assertEqual(f.v2_verified_form_scroll['notches'],6)
  del f.v2_verified_form_scroll;f.v2_form_scroll_scope['identity']={'prompt':'other'};retain_navigation(f)
  self.assertFalse(hasattr(f,'v2_verified_form_scroll'))
 def test_partial_overall_word_needs_literal_preference_and_short_label(self):
  from v2_form_reader import overall_label
  for text in ('bverall Preference *','verall preference'):
   self.assertEqual(overall_label(text,.95),'Overall Preference')
  for text in ('overall performance','Rationale for overall preference','overall preference reason'):
   self.assertEqual(overall_label(text,.95),text)
