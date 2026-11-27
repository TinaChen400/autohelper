import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
from vision import Detector,Target
from player_structure_memory import save,load


class PlayerStructureMemoryTests(unittest.TestCase):
    def test_real_shifted_locked_page_uses_saved_structure(self):
        import cv2
        root=Path(__file__).parent/'fixtures'
        detector=Detector()
        detector.player_layouts=load(root/'nov24_structure_before_shift.json')
        image=cv2.imread(str(root/'nov24_shifted_locked_start.png'))
        result=detector.regional_players(image)
        self.assertIsNotNone(result)
        self.assertEqual(result[0]['A'].state,'active')
        self.assertEqual(result[0]['B'].state,'locked')
        self.assertEqual(result[0]['B'].button[1],544)

    def test_restart_reuses_structure_but_checks_current_controls_and_identity(self):
        image=np.full((800,1400,3),30,np.uint8)
        targets={name:Target(name,(x,300,100,20),(x,500,30,30),'idle',.99)
                 for name,x in (('A',200),('B',850))}
        headings={}
        for name,t in targets.items():
            x,y,w,h=t.label;q=np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
            headings[name]={'box':(x,y,x+w,y+h),
                'hash':hashlib.blake2b(image[y:y+h,x:x+w].tobytes(),digest_size=16).digest(),
                'lines':[(q,'Response '+name,.99)]}
        q=np.array([[200,100],[400,100],[400,120],[200,120]])
        cues=[(q,'Omni Tts Elo',.99),(q,'Inputs',.99)]
        digest=hashlib.blake2b(image[98:122,198:402].tobytes(),digest_size=16).hexdigest()
        layout={'shape':image.shape,'targets':targets,'headings':headings,'cues':cues,
                'cue_hashes':{'0':digest,'1':digest}}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'memory.json';save([layout],path)
            detector=object.__new__(Detector);detector.player_layouts=load(path)
        detector.ocr=Mock(side_effect=AssertionError('unchanged labels need no OCR'))
        detector.read_question_marker=Mock(return_value=(('prompt','12345'),('run','67890')))
        detector.last_marker_lines=[]
        buttons=[(t.button,'idle') for t in targets.values()]
        with patch('vision.player_buttons',return_value=buttons):
            self.assertIsNotNone(detector.regional_players(image))
            detector.read_question_marker.assert_called_once()
            detector.read_question_marker.return_value=()
            self.assertIsNone(detector.regional_players(image))
        with patch('vision.player_buttons',return_value=buttons[:1]):
            self.assertIsNone(detector.regional_players(image))
        detector.ocr.assert_not_called()

    def test_corrupt_memory_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'memory.json';path.write_text('broken')
            self.assertEqual(load(path),[])
