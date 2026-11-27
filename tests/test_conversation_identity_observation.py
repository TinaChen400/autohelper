import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
from conversation_auto import ConversationAuto
from rating_reader import option_name, question_marker


class IdentityObservationTests(unittest.TestCase):
    def test_native_gray_badge_compression_keeps_identity_but_other_question_does_not(self):
        import cv2
        root=Path(__file__).parent/'fixtures'
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.identity_patch=cv2.imread(str(root/'native_gray_identity_bound.png'))
        self.assertTrue(flow.same_identity_pixels(cv2.imread(str(root/'native_gray_identity_codec.png'))))
        self.assertFalse(flow.same_identity_pixels(cv2.imread(str(root/'native_gray_identity_other_question.png'))))

    def test_edge_color_jitter_is_allowed_but_changed_glyph_is_not(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        patch=np.full((22,180,3),245,np.uint8)
        patch[5:17,8:170:5]=80
        flow.identity_patch=patch
        image=np.full((90,300,3),255,np.uint8)
        image[30:52,50:230]=patch+1
        self.assertTrue(flow.same_identity_pixels(image))
        image[36:46,70:73]=80
        self.assertFalse(flow.same_identity_pixels(image))
    def test_only_identical_header_pixels_can_resolve_ocr_disagreement(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        patch=np.random.default_rng(42).integers(0,255,(18,140,3),dtype=np.uint8)
        flow.identity_patch=patch
        image=np.full((120,400,3),255,np.uint8);image[30:48,200:340]=patch
        self.assertTrue(flow.same_identity_pixels(image))
        moved=np.full_like(image,255);moved[60:78,200:340]=patch
        self.assertTrue(flow.same_identity_pixels(moved))
        moved[66:74,280:286]=0
        self.assertFalse(flow.same_identity_pixels(moved))
    def test_observed_complete_labels_keep_literal_identifiers(self):
        self.assertEqual(dict(question_marker([(None,'Prampt #13589694Run #27242',.924)])),
                         {'prompt':'13589694','run':'27242'})
        self.assertEqual(option_name('Conversation8'),'Response B')
        self.assertIsNone(option_name('8'))
        lines=[(None,'Promp#13589322Run#27242',.99)]
        self.assertEqual(dict(question_marker(lines)),{'prompt':'13589322','run':'27242'})

    def observe(self, marker):
        with tempfile.TemporaryDirectory() as folder:
            flow=ConversationAuto.__new__(ConversationAuto)
            flow.identity=(('prompt','13589322'),('run','27242'))
            flow.hwnd=1;flow.folder=Path(folder);flow.mouse=Mock()
            flow.grab=Mock(return_value=(np.zeros((20,20,3),dtype=np.uint8),None))
            flow.detector=Mock();flow.detector.ui_lines.return_value=[]
            with patch('conversation_ocr.refine_timer_lines',return_value=[]), \
                 patch('conversation_auto.question_marker',return_value=marker):
                return flow.observe()

    def test_missing_prompt_does_not_claim_question_changed(self):
        self.observe((('run','27242'),))

    def test_different_readable_prompt_still_stops(self):
        with self.assertRaisesRegex(RuntimeError,'题号变化'):
            self.observe((('prompt','99999999'),('run','27242')))
