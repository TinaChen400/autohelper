"""Actual startup failure pixels: native OCR and production player detector."""
import json,time,unittest
from pathlib import Path
from unittest.mock import Mock
import cv2,numpy as np
from vision import Detector,Target,classify_task,locate_players

FIX=Path('tests/fixtures/dec02_dual_startup_timeout')

class DualStartupTimeoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image=cv2.imread(str(FIX/'page.png'));cls.detector=Detector();cls.detector.player_layouts=[]
        cls.crops=[];read=cls.detector.ocr
        def bounded(image,*args,**kwargs):
            cls.crops.append(image.shape)
            return read(image,*args,**kwargs)
        cls.detector.ocr=bounded
        cls.detector.ui_lines=Mock(side_effect=AssertionError('Dual startup must not detect the whole page'))
        began=time.monotonic();cls.result=cls.detector.detect(cls.image);cls.seconds=time.monotonic()-began

    def test_incident_was_ocr_timeout_before_any_players_were_found(self):
        rows=[json.loads(s) for s in (FIX/'events.jsonl').read_text(encoding='utf-8').splitlines()]
        stopped=next(r for r in rows if r['event']=='session_stopped')
        self.assertIn('OCR',stopped['reason']);self.assertEqual(stopped['last_readings'],{})

    def test_actual_native_page_uses_bounded_dual_form_path(self):
        targets,issues,_=self.result
        self.assertEqual(set(targets),{'A','B'})
        self.assertEqual(classify_task(targets,self.detector.last_task_lines,self.image.shape)[0],('A','B'))
        self.assertEqual(self.detector.last_structure_path,'dual_rating_native_labels')
        self.assertEqual(targets['A'].state,'active');self.assertEqual(targets['B'].state,'locked')
        self.assertTrue(self.crops)
        self.assertTrue(all(shape[0]<self.image.shape[0]*.3 for shape in self.crops))
        from rating_reader import question_marker
        self.assertEqual(dict(question_marker(self.detector.last_task_lines)),{'prompt':'15565724','run':'33990'})
        self.assertLess(self.seconds,35)

    def test_reference_instructions_still_override_dual_rating_labels(self):
        targets=self.result[0]
        for text in ['Play Input first','Generate speech using this voice']:
            lines=self.detector.last_task_lines+[(np.zeros((4,2)),text,.99)]
            self.assertIsNone(classify_task(targets,lines,self.image.shape)[0])

    def test_production_location_requires_no_scrolling_on_this_page(self):
        detector=Mock(last_task_lines=self.detector.last_task_lines)
        detector.detect.return_value=self.result
        mouse=Mock()
        _,targets,_,_=locate_players(detector,lambda:self.image,mouse,Mock(),required=None)
        self.assertEqual(set(targets),{'A','B'});mouse.scroll.assert_not_called()
        self.assertIn('并排 A/B 播放器',detector.last_mode_evidence)
