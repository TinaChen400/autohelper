import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import cv2
import numpy as np
from rating_reader import refine_rating_options
from playback import read_players


class PreparedRepairTests(unittest.TestCase):
    def test_conflicting_option_boxes_are_not_added(self):
        row={'key':'quality','label_box':(10,40,100,15),'options':{}}
        options=[{'Both Good':(150,40,65,15)}, {'Both Good':(250,40,65,15)}]
        detector=SimpleNamespace(ocr=Mock(return_value=([],None)))
        with patch('rating_reader.dimensions_from_lines',side_effect=[[{'key':'quality','options':o}] for o in options]):
            fixed=refine_rating_options(detector,np.full((100,400,3),255,np.uint8),[row],['quality'])
        self.assertNotIn('Both Good',fixed[0]['options'])

    def test_recovered_option_preserves_manual_selection(self):
        row={'key':'quality','label_box':(10,40,100,15),'options':{'Response A':(140,40,50,15)}}
        original=copy.deepcopy(row)
        detector=SimpleNamespace(ocr=Mock(return_value=([],None)))
        with patch('rating_reader.dimensions_from_lines',return_value=[{'key':'quality','options':{'Both Good':(250,40,65,15)}}]),patch('rating_reader.selected_state',return_value=('Response A','selected',{})):
            fixed=refine_rating_options(detector,np.full((100,400,3),255,np.uint8),[row],['quality'])
        self.assertEqual(fixed[0]['selected'],'Response A')
        self.assertIn('Both Good',fixed[0]['options'])
        self.assertEqual(row,original)

    def test_true_zero_stays_zero_during_terminal_verification(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([['0:00 / 0:09',.99]],None)),fast_ui_ocr=False)
        with patch('playback.glyph_state',return_value='idle'),patch('playback.faded_timer_consensus',return_value=(0,9)):
            value=read_players(detector,np.full((100,400,3),255,np.uint8),{'B':SimpleNamespace(button=(10,20,32,32))},verify_terminal=True)['B']
        self.assertEqual((value.current,value.total),(0,9))

    def test_partial_position_is_not_promoted_to_complete(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([['0:05 / 0:09',.99]],None)),fast_ui_ocr=False)
        with patch('playback.glyph_state',return_value='idle'):
            value=read_players(detector,np.full((100,400,3),255,np.uint8),{'B':SimpleNamespace(button=(10,20,32,32))},verify_terminal=True)['B']
        self.assertEqual((value.current,value.total),(5,9))
