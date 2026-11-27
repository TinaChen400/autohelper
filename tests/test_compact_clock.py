"""Shared literal-clock contract, including real remote compressed frames."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest
import cv2
import numpy as np
from playback import compact_timer_consensus,read_players,read_players_quick,Reading
from vision import Detector

class CompactClockTests(unittest.TestCase):
    def test_long_minute_clock_does_not_turn_eight_into_nine(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures'/'nov21_long_clock.png'))
        target=SimpleNamespace(button=(367,607,24,26))
        detector=Detector()
        value=read_players(detector,image,{'A':target})['A']
        self.assertEqual(value,Reading('idle',60,88))
        fast=read_players_quick(detector,image,{'A':target},{'A':value})['A']
        self.assertEqual(fast,value)

    def test_first_contact_reads_real_six_second_clock_without_history(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures'/'nov21_first_contact_six_seconds.png'))
        detector=Detector()
        reading=read_players(detector,image,{'A':SimpleNamespace(button=(366,545,24,25))})['A']
        self.assertEqual(reading,Reading('idle',0,6))

    def test_actual_start_progress_and_terminal_use_identical_reader(self):
        d=Detector()
        cases=[('timer_unreadable_A.png','A',(16,10,25,26),(0,6)),
               ('timer_unreadable_B.png','B',(652,10,26,26),(3,5)),
               ('capture_end_frame.png','A',(16,10,25,26),(6,6)),
               ('capture_end_frame.png','B',(652,10,26,26),(5,5))]
        for file,name,box,want in cases:
            with self.subTest(file=file,name=name):
                im=cv2.imread(str(Path(__file__).parent/'fixtures'/('nov16_'+file)))
                result=read_players_quick(d,im,{name:SimpleNamespace(button=box)},
                                         {name:Reading('idle',0,want[1])})[name]
                self.assertEqual((result.current,result.total),want)
                d.timer_history={name:{'timer':(0,want[1]),'state':'idle',
                                       'geometry':(im.shape[:2],box)}}
                full=read_players(d,im,{name:SimpleNamespace(button=box)})[name]
                self.assertEqual((full.state,full.current,full.total),
                                 (result.state,result.current,result.total))

    def test_missing_conflicting_or_wrong_duration_never_uses_history(self):
        im=np.zeros((80,300,3),np.uint8);box=(5,20,30,30)
        for values in ([[],[]],[[['0:01/0:05',.99]],[['0:02/0:05',.99]]],
                       [[['0:01/0:06',.99]],[['0:01/0:06',.99]]],
                       [[['001005',.99]],[['001005',.99]]]):
            with self.subTest(values=values):
                d=SimpleNamespace(ocr=Mock(side_effect=[(v,None) for v in values]+[([],None)]*4))
                self.assertIsNone(compact_timer_consensus(d,im,box,5))

if __name__=='__main__':unittest.main()
