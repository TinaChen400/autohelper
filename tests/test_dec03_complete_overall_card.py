import unittest
from pathlib import Path
from unittest.mock import Mock
import cv2
from vision import Detector
from conversation_overall_card import read_complete_card
from conversation_form import KEYS,matches_schema


class CompleteOverallCardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image=cv2.imread(str(Path(__file__).parent/'fixtures/dec03_complete_overall_card/form.png'))
        cls.detector=Detector();read=cls.detector.ui_lines;cls.observed=[]
        def capture(*args,**kwargs):
            result=read(*args,**kwargs);cls.observed.append(result);return result
        cls.detector.ui_lines=capture
        cls.screen=read_complete_card(cls.detector,cls.image)

    def test_actual_current_card_without_reject_link(self):
        self.assertIsNotNone(self.screen)
        self.assertEqual([r['key'] for r in self.screen['rows']],['overall'])
        self.assertEqual(self.screen['rationale_minimum_characters'],50)
        self.assertEqual(self.screen['preference_scope'],'spoken_delivery')
        self.assertTrue(matches_schema(self.screen,KEYS))
        self.assertEqual(len(self.screen['submit_boxes']),1)
        self.assertFalse(self.screen['submit_enabled'])
        self.assertIsNone(self.screen['rows'][0]['selected'])

    def test_native_codec_gap_and_tiny_tie_label_are_read_from_actual_pixels(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/dec03_complete_overall_card/native_gap.png'))
        screen=read_complete_card(Detector(),image)
        self.assertIsNotNone(screen)
        self.assertEqual(set(screen['rows'][0]['options']),{'Response A','Response B','Both Good','Both Bad'})
        self.assertEqual(screen['rationale_minimum_characters'],50)

    def test_clipped_panel_cannot_prove_complete_form(self):
        detector=Mock()
        self.assertIsNone(read_complete_card(detector,self.image[:800]))
        detector.ui_lines.assert_not_called()

    def test_missing_or_different_limit_is_not_assumed(self):
        self.assertTrue(self.observed)
        for replacement in ('minimum 20 charaners','unreadable limit'):
            rows=[(q,t.replace('minimum 50 charaners',replacement),s) for q,t,s in self.observed[0]]
            self.assertIsNone(read_complete_card(Mock(ui_lines=Mock(return_value=rows)),self.image))

    def test_missing_option_and_missing_textarea_are_rejected(self):
        rows=[(q,t,s) for q,t,s in self.observed[0] if t.replace(' ','').lower()!='bothbad']
        self.assertIsNone(read_complete_card(Mock(ui_lines=Mock(return_value=rows)),self.image))
        broken=self.image.copy()
        x,y,w,h=self.screen['complete_overall_card']['rationale_field']
        px,py,pw,ph=self.screen['complete_overall_card']['panel']
        background=tuple(int(v) for v in broken[py+ph-10,px+10])
        cv2.rectangle(broken,(x-5,y-5),(x+w+5,y+h+5),background,-1)
        self.assertIsNone(read_complete_card(Mock(ui_lines=Mock(return_value=self.observed[0])),broken))


if __name__=='__main__':unittest.main()
