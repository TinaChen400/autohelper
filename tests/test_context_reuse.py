from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
from audio_lab.task_context import capture_context,context_from_lines


class ContextReuseTests(unittest.TestCase):
    def test_wide_body_does_not_accept_high_confidence_partial_page_text(self):
        root=Path(__file__).resolve().parents[1]
        if not (root/'audio_lab/models/english-ocr/en_PP-OCRv4_rec_mobile.onnx').exists():
            self.skipTest('Local English OCR model not installed')
        quad=np.array([[10,10],[390,10],[390,30],[10,30]])
        engine=Mock(return_value=([(quad,'Here is the transcript: The full sentence has its beginning and ending.',.99)],None))
        detector=SimpleNamespace(text_ocr=engine,english_page_ocr=True,
            last_task_lines=[(quad,'Here is the transcript: ending.',.99)])
        with tempfile.TemporaryDirectory() as folder:
            result=capture_context(detector,np.full((200,1000,3),255,np.uint8),(0,0,1000,100),folder)
        engine.assert_called_once()
        self.assertEqual(result['target_text'],'The full sentence has its beginning and ending.')

    def test_header_only_old_context_is_not_preserved_as_valid_text(self):
        import json
        root=Path(__file__).resolve().parents[1]
        if not (root/'audio_lab/models/english-ocr/en_PP-OCRv4_rec_mobile.onnx').exists():
            self.skipTest('Local English OCR model not installed')
        detector=SimpleNamespace(text_ocr=Mock(return_value=([],None)),english_page_ocr=True,
            last_input_plain_text=True,last_task_lines=[])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'task_context.json'
            path.write_text(json.dumps({'target_text':'Prompt #13519757 Run #27120','supported_english_text':True}))
            capture_context(detector,np.full((200,500,3),255,np.uint8),(0,0,500,100),folder)
            self.assertFalse(json.loads(path.read_text(encoding='utf-8'))['supported_english_text'])

    def test_header_only_is_not_a_valid_transcript(self):
        for text in ('Prompt #13519757 Run #27120',
                     'Inputs Pr0mpt #13598528 Run #27359 Px0mpt #13698528'):
            result=context_from_lines([(np.zeros((4,2)),text,.99)],allow_plain=True)
            self.assertEqual(result['target_text'],'')
            self.assertFalse(result['supported_english_text'])

    def test_header_variants_and_translation_controls_are_not_spoken(self):
        lines=[(np.array([[0,0],[900,0],[900,20],[0,20]]),
                'PIompt #13698528 Run #27359 The traveling exhibition requires a loan contract.',.99),
               (np.array([[0,30],[200,30],[200,50],[0,50]]),'Transtate to English',.99)]
        result=context_from_lines(lines,allow_plain=True)
        self.assertEqual(result['target_text'],'The traveling exhibition requires a loan contract.')
        spoken=context_from_lines([(np.zeros((4,2)),'Run 3 times around the field.',.99)],allow_plain=True)
        self.assertEqual(spoken['target_text'],'Run 3 times around the field.')

    def test_verified_plain_ab_body_excludes_inputs_and_prompt_header(self):
        text='Inputs Pr0mpt #13698351Run #27359 I will stamp each donation form with the receipt date.'
        line=(np.array([[0,0],[900,0],[900,20],[0,20]]),text,.99)
        result=context_from_lines([line],allow_plain=True)
        self.assertEqual(result['target_text'],'I will stamp each donation form with the receipt date.')
        self.assertTrue(result['supported_english_text'])
        self.assertFalse(context_from_lines([line])['supported_english_text'])

    def test_clear_english_body_reuses_pixels_but_weak_text_gets_new_crop_ocr(self):
        root=Path(__file__).resolve().parents[1]
        if not (root/'audio_lab/models/english-ocr/en_PP-OCRv4_rec_mobile.onnx').exists():
            self.skipTest('Local English OCR model not installed')
        def line(text,y,confidence):return (np.array([[10,y],[390,y],[390,y+20],[10,y+20]]),text,confidence)
        image=np.full((200,500,3),255,np.uint8)
        for score in (.99,.84):
            with self.subTest(score=score),tempfile.TemporaryDirectory(dir=root/'artifacts') as folder:
                lines=[line('Here is the transcript:',10,score),line('A clear complete target sentence.',40,score)]
                engine=Mock(return_value=([line('Here is the transcript: A corrected target sentence.',10,.99)],None))
                detector=SimpleNamespace(text_ocr=engine,english_page_ocr=True,last_task_lines=lines)
                result=capture_context(detector,image,(0,0,500,100),folder)
                if score>=.9:
                    engine.assert_not_called()
                    self.assertEqual(result['target_text'],'A clear complete target sentence.')
                else:
                    engine.assert_called_once()
                    self.assertEqual(result['target_text'],'A corrected target sentence.')
