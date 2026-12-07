import json,unittest,tempfile,threading,hashlib
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock,patch
import cv2,numpy as np
from v2_rationale_placeholder import verify,install
from conversation_v2 import ConversationV2
from conversation_auto import ConversationAuto
from conversation_rationale import RationaleBlocked

ROOT=Path(__file__).parent/'fixtures/dec07_v2_placeholder_ate'
class PlaceholderTests(unittest.TestCase):
 def setUp(self):
  self.proof=json.loads((ROOT/'evidence.json').read_text(encoding='utf-8'))
  self.assertEqual(hashlib.sha256((ROOT/'form.png').read_bytes()).hexdigest(),self.proof['image_sha256'])
  self.image=cv2.imread(str(ROOT/'form.png'))
  self.line=(np.array([[0,0],[1800,0],[1800,35],[0,35]]),self.proof['initial_read'],.99)
 def test_complete_grey_template_at_two_scales(self):
  detector=Mock();detector.ui_lines.return_value=[self.line]
  ok,proof=verify(detector,self.image,self.proof['field'],self.proof['initial_read'])
  self.assertTrue(ok);self.assertEqual(len(proof['scaled_reads']),2)
 def test_partial_prefix_and_added_user_text_are_never_empty(self):
  detector=Mock()
  for contents in ['Required. In 1-2 sentences',self.proof['initial_read']+' My own reason.']:
   self.assertFalse(verify(detector,self.image,self.proof['field'],contents)[0])
  detector.ui_lines.assert_not_called()
 def test_dark_typed_text_and_disagreeing_read_are_rejected(self):
  detector=Mock();detector.ui_lines.return_value=[self.line]
  dark=self.image.copy();x,y,w,h=self.proof['field'];crop=dark[y+5:y+h-5,x+6:x+w-6]
  crop[cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)<210]=25
  self.assertFalse(verify(detector,dark,self.proof['field'],self.proof['initial_read'])[0])
  detector.ui_lines.side_effect=[[self.line],[(self.line[0],'User typed words',.99)]]
  self.assertFalse(verify(detector,self.image,self.proof['field'],self.proof['initial_read'])[0])
 def test_install_only_affects_bound_detector_and_restores(self):
  import conversation_rationale as module
  detector=Mock();other=Mock()
  with patch.object(module,'verify_clipped_placeholder',return_value=(False,{})) as original,patch('v2_rationale_placeholder.verify',return_value=(True,{})) as local:
   restore=install(detector)
   self.assertFalse(module.verify_clipped_placeholder(other,self.image,self.proof['field'],'x')[0])
   self.assertTrue(module.verify_clipped_placeholder(detector,self.image,self.proof['field'],'x')[0])
   local.assert_called_once();restore();self.assertIs(module.verify_clipped_placeholder,original)
 def test_blocked_reason_stops_immediately_instead_of_waiting(self):
  flow=ConversationV2.__new__(ConversationV2);flow.rationale_review_pending=True
  flow.v2_last_status='总体理由已有文字';flow.log=Mock()
  with patch.object(ConversationAuto,'wait_for_manual_submit') as base:
   with self.assertRaisesRegex(RationaleBlocked,'不静默等待'):flow.wait_for_manual_submit()
   base.assert_not_called()
 def test_normal_submit_confirmation_still_uses_existing_path(self):
  flow=ConversationV2.__new__(ConversationV2)
  with patch.object(ConversationAuto,'wait_for_manual_submit',return_value=True) as base:
   self.assertTrue(flow.wait_for_manual_submit(after_automatic_submit=True))
   base.assert_called_once_with(after_automatic_submit=True)
 def test_input_context_failure_stops_continuous_worker_after_first_attempt(self):
  from conversation_auto import conversation_work
  from human_mouse import Cancelled
  with tempfile.TemporaryDirectory() as tmp:
   flow=SimpleNamespace(folder=Path(tmp),mouse=SimpleNamespace(),
    run=Mock(side_effect=Cancelled('v2 输入权限等待超时：未继续点击')))
   app=SimpleNamespace(detector=Mock(),activate=Mock(),conversation_continuous=True,
      conversation_auto_submit=True,conversation_test_before_submit=False)
   with patch('v2_policy.enabled',return_value=True),patch('conversation_v2.ConversationV2',return_value=flow) as factory:
    with self.assertRaisesRegex(RuntimeError,'输入权限等待超时'):conversation_work(app,123)(threading.Event(),Mock())
    factory.assert_called_once();flow.run.assert_called_once()
 def test_initial_context_error_keeps_cancel_type_and_clear_reason(self):
  from human_mouse import Cancelled
  with tempfile.TemporaryDirectory() as tmp:
   flow=ConversationV2.__new__(ConversationV2)
   flow.folder=Path(tmp);flow.identity=();flow.hwnd=1;flow.log=Mock();flow.status=Mock()
   flow.grab=Mock(side_effect=RuntimeError('no desktop'))
   with patch('v2_fast_start.try_start_view',return_value=None),\
        patch('v2_page_scan.scan',side_effect=Cancelled('远程停止操作无法及时获得焦点或鼠标权限；未继续点击。')),\
        patch('conversation_v2.exception'),patch('v2_single_comparison.uninstall'):
    with self.assertRaisesRegex(Cancelled,'不是网页停计时操作'):flow.run()
   self.assertEqual(flow.v2_stage,'identify')
