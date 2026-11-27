import unittest
from unittest.mock import Mock
import numpy as np
from conversation_rationale import field_text,stitch_fragment_reads,readback_matches


class MultiscaleReadbackTests(unittest.TestCase):
    def test_rn_ligature_requires_independent_complete_count(self):
        expected='Both turn from playful teasing to an apology.'
        observed='Both tum from playful teasing to an apology.'
        self.assertFalse(readback_matches(expected,observed))
        self.assertFalse(readback_matches(expected,observed,actual_count=len(expected)-1))
        self.assertTrue(readback_matches(expected,observed,actual_count=len(expected)))
        self.assertFalse(readback_matches(expected,observed.replace('an apology','no apology'),actual_count=len(expected)))
        self.assertFalse(readback_matches('when the subject','wnen the subject',actual_count=16))
        self.assertFalse(readback_matches('for now','fomow',actual_count=7))

    def test_single_physical_line_may_have_multiple_ocr_boxes(self):
        text='Both explain the benefits at a measured pace then sound more serious when discussing the family losses and suitable pauses'
        flat=''.join(c for c in text.lower() if c.isalnum())
        first=self.lines(flat[:25])+[(np.array([[110,0],[210,0],[210,20],[110,20]]),flat[25:50],.99)]
        detector=Mock();detector.ui_lines.side_effect=[self.lines(text.replace('when','wnen'))]*3+[
            first,self.lines(flat[28:80]),self.lines(flat[58:])]
        self.assertEqual(field_text(detector,np.zeros((80,1000,3),np.uint8),(0,0,1000,80),expected=text),flat)

    def test_fragment_overlap_must_cover_the_whole_owned_text(self):
        text='Both explain the benefits at a measured pace then sound more serious when discussing family losses'
        flat=''.join(c for c in text.lower() if c.isalnum())
        reads=[flat[:45],flat[25:65],flat[45:]]
        self.assertEqual(stitch_fragment_reads(reads,text),flat)
        reads[-1]=reads[-1][:-1]
        self.assertIsNone(stitch_fragment_reads(reads,text))

    def test_changed_word_is_not_repaired_from_expected_text(self):
        text='thecarefullyreadwordsareactualevidenceandnotanexcusetoinventunreadcharacters'
        changed=text.replace('notan','alsoan')
        self.assertIsNone(stitch_fragment_reads([changed[:42],changed[22:64],changed[44:]],text))

    def lines(self,text):
        return [(np.array([[0,0],[100,0],[100,20],[0,20]]),text,.99)]

    def test_alternate_scale_must_read_the_actual_complete_text(self):
        detector=Mock()
        detector.ui_lines.side_effect=[self.lines('wnen the subjec'),self.lines('when the subject')]
        self.assertEqual(field_text(detector,np.zeros((80,400,3),np.uint8),(0,0,400,80),
                                   expected='when the subject'),'when the subject')
        self.assertEqual(detector.ui_lines.call_count,2)

    def test_near_matches_are_never_promoted_to_verified_text(self):
        detector=Mock();detector.ui_lines.return_value=self.lines('wnen the subjec')
        self.assertEqual(field_text(detector,np.zeros((80,400,3),np.uint8),(0,0,400,80),
                                   expected='when the subject'),'wnen the subjec')
        self.assertEqual(detector.ui_lines.call_count,3)
