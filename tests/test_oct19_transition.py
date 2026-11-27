import unittest
from unittest.mock import Mock
import numpy as np
from vision import Detector,associate
from rating_reader import question_marker,marker_changed

def line(text,x,y,w=100,h=15):
    return (np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]]),text,.99)

class OctoberTransitionTests(unittest.TestCase):
    def test_initial_detection_replaces_truncated_prompt_with_full_header(self):
        d=object.__new__(Detector)
        d.ui_lines=Mock(return_value=[line('Prompt #67 Run #25465',5,10)])
        d.question_marker_lines=Mock(return_value=[line('Prompt #670509 Run #25465',5,10)])
        result=d.refine_marker_lines(np.zeros((1100,1920,3),np.uint8),
            [line('Prompt #67 Run #25465',1200,210)])
        self.assertEqual(dict(question_marker(result)),{'prompt':'670509','run':'25465'})

    def test_split_header_keeps_prompt_and_digits(self):
        d=object.__new__(Detector)
        d.ui_lines=Mock(return_value=[line('Prompt',5,10),line('#10773376',110,10),line('Run #25450',220,10)])
        result=d.read_question_marker(np.zeros((1100,1920,3),np.uint8),fresh=True)
        self.assertEqual(dict(result),{'prompt':'10773376','run':'25450'})

    def test_submission_read_ignores_previous_text_boxes(self):
        d=object.__new__(Detector);image=np.zeros((1100,1920,3),np.uint8)
        d.marker_region=(image.shape,1,1,100,30);d.marker_text_boxes=[(1,1,100,30)]
        d.ocr=Mock(side_effect=AssertionError('stale crop reused'))
        d.ui_lines=Mock(return_value=[line('Prompt #12816665 Run #25151',5,10)])
        self.assertEqual(dict(d.read_question_marker(image,fresh=True))['prompt'],'12816665')

    def test_truncated_real_prompt_is_not_a_new_question(self):
        self.assertFalse(marker_changed((('prompt','12816461'),('run','25151')),
                                        (('prompt','1'),('run','25450')),form_reset=True))

    def test_short_prompt_is_reread_from_enlarged_header(self):
        d=object.__new__(Detector)
        d.ui_lines=Mock(side_effect=[[line('Prompt #1 Run #25450',5,10)],
                                     [line('Prompt #10773530 Run #25450',10,20)]])
        result=d.read_question_marker(np.zeros((1100,1920,3),np.uint8),fresh=True)
        self.assertEqual(dict(result)['prompt'],'10773530')
        self.assertEqual(d.ui_lines.call_count,2)

    def test_small_inputs_label_binds_only_unique_reference_above_responses(self):
        lines=[line('Inputs',196,223,h=13),line('Response A',250,580),line('Response B',1045,580)]
        buttons=[((223,394,32,32),'idle'),((220,753,32,32),'idle'),((1016,753,32,32),'idle')]
        found,_=associate(lines,buttons,(1124,1920,3))
        self.assertEqual(set(found),{'Input','A','B'})
        found,_=associate(lines,buttons[1:],(1124,1920,3))
        self.assertNotIn('Input',found)
