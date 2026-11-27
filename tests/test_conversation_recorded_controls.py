import json,unittest
from pathlib import Path
from unittest.mock import Mock
import cv2
import numpy as np
from conversation_auto import player_rows
from conversation_ocr import refine_timer_lines,split_joined_lines

class RecordedControlTests(unittest.TestCase):
    def test_separator_decoder_never_changes_digits_or_guesses_duration(self):
        from conversation_ocr import separator_timer
        self.assertEqual(separator_timer('020 / 1:02',62),(20,62))
        self.assertIsNone(separator_timer('020 / 1:03',62))
        self.assertIsNone(separator_timer('069 / 1:02',62))
        self.assertIsNone(separator_timer('020 / 102',62))

    def setUp(self):
        root=Path(__file__).parent/'fixtures'
        self.image=cv2.imread(str(root/'conversation_joined_pause.jpg'))
        self.fixture=json.loads((root/'conversation_joined_pause.json').read_text())
        self.lines=[(r['box'],r['text'],r['score']) for r in self.fixture['lines']]
    def test_original_video_joined_pause_has_safe_text_target(self):
        b=player_rows(self.lines,self.image)['B']
        self.assertEqual(b['control'],'pause');self.assertEqual(b['timer'],(13,27))
        x,y,w,h=b['button']
        self.assertTrue(490<=x<x+w<=552 and 728<=y<y+h<=766)
    def test_missing_timer_colon_is_not_invented(self):
        self.assertNotIn('A',player_rows(self.lines,self.image))
    def test_original_pixels_recover_both_players_with_timer_consensus(self):
        from vision import Detector
        lines=refine_timer_lines(Detector(),self.image,self.lines)
        players=player_rows(lines,self.image)
        self.assertEqual(players['A']['timer'],(27,27))
        self.assertEqual(players['B']['timer'],(13,27))
    def test_disagreeing_timer_rereads_are_rejected(self):
        q=np.array([[100,100],[180,100],[180,120],[100,120]])
        detector=Mock();detector.ui_lines.return_value=[]
        detector.ocr.side_effect=[([('0:27/0:27',.99)],0),([('0:26/0:27',.99)],0)]
        result=refine_timer_lines(detector,self.image,[(q,'0:27/027',.99)])
        self.assertEqual(result[0][1],'0:27/027')
    def test_no_pixels_cannot_turn_joined_row_into_click_target(self):
        lines=[(np.array([[100,100],[240,100],[240,120],[100,120]]),'Pause0:13/0:27',.99)]
        self.assertEqual(split_joined_lines(lines,np.full((300,400,3),255,np.uint8)),lines)
    def test_timer_refinement_requires_literal_valid_reread(self):
        q=np.array([[100,100],[180,100],[180,120],[100,120]])
        detector=Mock();detector.ui_lines.return_value=[(q,'0:27/0:27',.99)]
        result=refine_timer_lines(detector,self.image,[(q,'0:27/027',.99)])
        self.assertEqual(result[0][1],'0:27/0:27')
        detector.ui_lines.return_value=[(q,'0:27/027',.99)]
        self.assertEqual(refine_timer_lines(detector,self.image,[(q,'0:27/027',.99)])[0][1],'0:27/027')
if __name__=='__main__':unittest.main()
