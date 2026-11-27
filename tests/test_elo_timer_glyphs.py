import unittest
from pathlib import Path
import cv2
from vision import Detector,Target
from playback import read_players,RoundTracker,Reading
from elo_timer_glyphs import read

ROOT=Path(__file__).resolve().parents[1]

class EloTimerGlyphTests(unittest.TestCase):
    def test_actual_b_origin_and_terminal_are_read_without_digit_substitution(self):
        detector=Detector()
        target={'B':Target('B',(1020,404,80,20),(1002,544,25,26),'locked',1)}
        start=cv2.imread(str(ROOT/'tests/fixtures/nov24_b_origin_28.png'))
        end=cv2.imread(str(ROOT/'tests/fixtures/nov24_b_terminal_28.png'))
        origin=read_players(detector,start,target)['B'];terminal=read_players(detector,end,target)['B']
        self.assertEqual(origin,Reading('active',0,28))
        self.assertEqual(terminal,Reading('idle',28,28))
        tracker=RoundTracker(('B',));tracker.observe({'B':origin},0)
        for at in range(1,28):tracker.observe({'B':Reading('active')},at)
        self.assertFalse(tracker.observe({'B':terminal},28))
        self.assertTrue(tracker.observe({'B':terminal},28.4))
        missing=end.copy();missing[549:566,1052:1130]=255
        self.assertIsNone(read(missing,target['B'].button))

