import unittest
from unittest.mock import Mock
import numpy as np
from screen_ocr import ui_text_lines
from vision import Detector


def quad(x=10,y=10):return np.array([[x,y],[x+80,y],[x+80,y+12],[x,y+12]],np.float32)


class CropReuseTests(unittest.TestCase):
    def test_fast_marker_reads_current_ids_without_old_value_reuse(self):
        detector=object.__new__(Detector);image=np.zeros((100,400,3),np.uint8)
        detector.marker_region=(image.shape,0,0,300,40)
        detector.marker_text_boxes=[(0,0,300,30)]
        detector.ocr=Mock(return_value=([('Prompt 30003 Run 90009',.99)],None))
        detector.ui_lines=Mock(side_effect=AssertionError('unnecessary detector'))
        self.assertEqual(dict(detector.read_question_marker(image)),{'prompt':'30003','run':'90009'})
        detector.ui_lines.assert_not_called()
    def test_reuses_only_text_pixels_and_always_uses_new_geometry(self):
        engine=Mock(side_effect=[([quad()],None),([quad(30)],None),([quad(30)],None)])
        crop=np.zeros((12,80,3),np.uint8)
        changed=crop.copy();changed[0,0]=1
        engine.get_crop_img_list.side_effect=[[crop],[crop.copy()],[changed]]
        engine.text_rec.side_effect=[([('Response A',.99)],0),([('Response B',.99)],0)]
        image=np.zeros((100,200,3),np.uint8)
        first=ui_text_lines(engine,image);second=ui_text_lines(engine,image)
        self.assertEqual(engine.text_rec.call_count,1)
        self.assertEqual(first[0][1],second[0][1])
        self.assertEqual(second[0][0][0,0],30)
        third=ui_text_lines(engine,image)
        self.assertEqual(third[0][1],'Response B')
        self.assertEqual(engine.text_rec.call_count,2)
        self.assertEqual(engine.call_count,3)

    def test_duplicate_crops_decode_once_without_dropping_either_box(self):
        engine=Mock(return_value=([quad(),quad(100)],None))
        crop=np.zeros((12,80,3),np.uint8)
        engine.get_crop_img_list.return_value=[crop,crop.copy()]
        engine.text_rec.return_value=([('Both Good',.99)],0)
        rows=ui_text_lines(engine,np.zeros((100,250,3),np.uint8))
        self.assertEqual(len(rows),2)
        self.assertEqual(len(engine.text_rec.call_args.args[0]),1)

    def test_marker_region_reads_new_ids_and_missing_field_falls_back(self):
        detector=object.__new__(Detector)
        detector.question_marker_lines=Mock(return_value=[(quad(),'Prompt 10001',1),(quad(120),'Run 90009',1)])
        detector.ui_lines=Mock(return_value=[(quad(),'Prompt 20002',1),(quad(120),'Run 90009',1)])
        image=np.zeros((400,800,3),np.uint8)
        self.assertEqual(dict(detector.read_question_marker(image))['prompt'],'10001')
        self.assertEqual(dict(detector.read_question_marker(image))['prompt'],'20002')
        self.assertEqual(detector.question_marker_lines.call_count,1)
        detector.ui_lines.return_value=[]
        detector.read_question_marker(image)
        self.assertEqual(detector.question_marker_lines.call_count,2)
