import unittest
from unittest.mock import Mock,patch
import numpy as np
import hashlib
from vision import Detector,Target


class RegionalPlayersTests(unittest.TestCase):
    def detector(self):
        detector=object.__new__(Detector)
        detector.ui_lines=Mock(return_value=[])
        detector.ocr=Mock(side_effect=[([('Inputs',.99)],None),([('Response A',.99)],None),([('Response B',.99)],None)])
        detector.read_question_marker=Mock(return_value=(('prompt','2'),('run','9')))
        detector.include_locked=lambda image,lines,targets,issues:(targets,issues)
        detector.last_marker_lines=[]
        return detector

    def test_fresh_controls_and_identity_allow_local_search_without_page_ocr(self):
        detector=self.detector();image=np.full((1000,1600,3),30,np.uint8)
        targets={name:Target(name,(x,y-180,30,20),(x,y,30,30),'idle',1)
            for name,x,y in (('Input',100,350),('A',100,750),('B',850,750))}
        buttons=[(target.button,'idle') for target in targets.values()]+[((1400,100,14,14),'idle')]
        detector.player_layouts=[{'shape':image.shape,'targets':targets,'cues':[]}]
        with patch('vision.player_buttons',return_value=buttons):
            found=detector.regional_players(image)
        self.assertIsNotNone(found)
        detector.ui_lines.assert_not_called()
        self.assertEqual(detector.ocr.call_count,3)
        detector.read_question_marker.assert_called_once_with(image)
        headings={}
        for name,target in targets.items():
            x,y,w,h=target.label;box=(x,y,x+w,y+h)
            text='Inputs' if name=='Input' else 'Response '+name
            q=np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
            headings[name]={'box':box,'hash':hashlib.blake2b(image[y:y+h,x:x+w].tobytes(),digest_size=16).digest(),
                'lines':[(q,text,.99)]}
        detector.player_layouts[0]['headings']=headings
        detector.ocr.reset_mock()
        changed=image.copy();changed[-1,-1]=100
        with patch('vision.player_buttons',return_value=buttons):
            self.assertIsNotNone(detector.regional_players(changed))
        detector.ocr.assert_not_called()

    def test_missing_identity_or_changed_layout_requires_full_search(self):
        detector=self.detector();image=np.zeros((1000,1600,3),np.uint8)
        buttons=[((100,350,30,30),'idle'),((100,750,30,30),'idle'),((850,750,30,30),'idle')]
        with patch('vision.player_buttons',return_value=buttons),patch('vision.associate',return_value=({},['missing'])):
            self.assertIsNone(detector.regional_players(image))
        detector.ocr.assert_not_called()
        detector.read_question_marker.assert_not_called()
        targets={name:Target(name,(box[0],box[1]-180,30,20),box,'idle',1) for name,(box,_) in zip(('Input','A','B'),buttons)}
        detector.player_layouts=[{'shape':image.shape,'targets':targets,'cues':[]}]
        detector.read_question_marker.return_value=()
        with patch('vision.player_buttons',return_value=buttons),patch('vision.associate',return_value=(targets,[])):
            self.assertIsNone(detector.regional_players(image))
