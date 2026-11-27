import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

import cv2
import numpy as np

from conversation_reference import is_reference_task,reference_rows,capture_reference,complete_reference_identity,required_reference_names,read_reference_schema,verify_reference_identity
from conversation_form import checked_screen,fill_and_submit
from rating_reader import dimension_key


def line(text,x,y,w=130,h=18):
    return np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]]),text,.99


class ReferenceTests(unittest.TestCase):
    def identity_flow(self):
        flow=Mock();flow.identity=(('prompt','15098141'),('run','27937'))
        flow.same_identity_pixels.return_value=False
        flow.detector.read_question_marker.return_value=()
        return flow

    def test_result_rebind_rereads_missing_header_without_claiming_question_changed(self):
        flow=self.identity_flow();image=np.zeros((100,100,3),np.uint8)
        flow.top.side_effect=[(image,[],{}),(image,[line('Prompt #15098141 Run #27937',10,10)],{})]
        self.assertIs(verify_reference_identity(flow),image)
        flow.mouse.wait.assert_called_once_with(.5)

    def test_result_rebind_confirms_actual_new_question_twice(self):
        from conversation_auto import QuestionChanged
        flow=self.identity_flow();image=np.zeros((100,100,3),np.uint8)
        flow.top.return_value=(image,[line('Prompt #15098142 Run #27937',10,10)],{})
        with self.assertRaises(QuestionChanged):verify_reference_identity(flow)
        self.assertEqual(flow.top.call_count,2)

    def test_result_rebind_requires_same_run_as_well_as_same_prompt(self):
        from conversation_auto import QuestionChanged
        flow=self.identity_flow();image=np.zeros((100,100,3),np.uint8)
        flow.top.return_value=(image,[line('Prompt #15098141 Run #27938',10,10)],{})
        with self.assertRaisesRegex(RuntimeError,'暂未读清') as raised:verify_reference_identity(flow)
        self.assertNotIsInstance(raised.exception,QuestionChanged)

    def test_result_rebind_missing_header_is_not_reported_as_question_change(self):
        from conversation_auto import QuestionChanged
        flow=self.identity_flow();flow.top.return_value=(np.zeros((100,100,3),np.uint8),[],{})
        with self.assertRaisesRegex(RuntimeError,'暂未读清') as raised:verify_reference_identity(flow)
        self.assertNotIsInstance(raised.exception,QuestionChanged)

    def test_live_prcmpt_label_keeps_identifier_digits_literal(self):
        from rating_reader import question_marker
        self.assertEqual(dict(question_marker([line('Prcmpt#15097565Run#27937',10,10)])),
            {'prompt':'15097565','run':'27937'})
        self.assertEqual(dict(question_marker([line('Prcmpt#15097566Run#27937',10,10)]))['prompt'],'15097566')

    def test_schema_reads_long_top_instruction_instead_of_a_visible_shortcut(self):
        flow=Mock();image=np.zeros((100,100,3),np.uint8)
        flow.grab.return_value=(image,None);flow.observe.return_value=(image,[],{})
        flow.detector.ui_lines.return_value=[line('read by a single speaker (Speaker 1).',10,10)]
        self.assertEqual(read_reference_schema(flow)[0],('Reference1',))
        flow.scroll_page.assert_called_once_with(image,down=False,notches=24)
        flow.detector.ui_lines.assert_called_once_with(image,max_aspect=64)

    def test_single_speaker_requires_explicit_instruction_not_missing_second_label(self):
        self.assertEqual(required_reference_names([line('read by a single speaker (Speaker 1).',20,20)]),('Reference1',))
        self.assertEqual(required_reference_names([line('Speaker 1 reference',20,20)]),('Reference1','Reference2'))
        with self.assertRaises(RuntimeError):
            required_reference_names([line('single speaker',20,20),line('Speaker 2 reference',20,50)])

    def test_complete_native_persona_skips_enlarged_ocr_but_missing_b_falls_back(self):
        image=np.full((400,800,3),255,np.uint8)
        lines=[line('Persona Likeness',20,100),line('Response A',400,100,75),
               line('Response B',510,100,75),line('Submit ratings',600,350)]
        detector=Mock();detector.fast_ui_ocr=True
        detector.rating_lines.return_value=lines
        with patch('conversation_form.read_rating_screen',side_effect=RuntimeError('fallback')) as fallback:
            self.assertEqual(checked_screen(detector,image,keys=('speaker',))['rows'][0]['key'],'speaker')
            fallback.assert_not_called()
            detector.rating_lines.return_value=[r for r in lines if r[1]!='Response B']
            with self.assertRaisesRegex(RuntimeError,'fallback'):checked_screen(detector,image,keys=('speaker',))

    def test_live_single_persona_form_survives_full_frame_ocr_scaling(self):
        from vision import Detector
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov4_reference_persona_form.jpg'))
        screen=checked_screen(Detector(),image,keys=('speaker',))
        self.assertEqual([row['key'] for row in screen['rows']],['speaker'])
        self.assertEqual(set(screen['rows'][0]['options']),{'Response A','Response B'})
        self.assertEqual(len(screen['submit_boxes']),1)

    def test_truncated_prompt_is_not_a_complete_reference_question_binding(self):
        self.assertFalse(complete_reference_identity([('prompt','15'),('run','27937')]))
        self.assertTrue(complete_reference_identity([('prompt','15097936'),('run','27937')]))

    def test_variant_is_not_the_five_question_conversation(self):
        self.assertTrue(is_reference_task([line('Who is speaking: reference voices',20,30)]))
        self.assertFalse(is_reference_task([line('Conversation A',20,30)]))
        self.assertEqual(dimension_key('Persona Likeness *'),'speaker')

    def test_native_reference_controls_are_bound_to_their_own_timers(self):
        image=np.full((300,800,3),245,np.uint8)
        lines=[]
        for role,x in ((1,40),(2,420)):
            lines.extend([line('Speaker '+str(role)+' reference',x,50),line('0:00 / 0:19',x+35,90,90)])
            if role==1:
                cv2.fillPoly(image,[np.array([[x+12,92],[x+12,102],[x+20,97]])],(20,20,20))
            else:
                cv2.rectangle(image,(x+12,92),(x+14,102),(20,20,20),-1)
                cv2.rectangle(image,(x+18,92),(x+20,102),(20,20,20),-1)
        rows=reference_rows(lines,image)
        self.assertEqual(set(rows),{'Reference1','Reference2'})
        self.assertEqual(rows['Reference1']['control'],'play reference1')
        self.assertEqual(rows['Reference2']['control'],'pause')
        self.assertEqual(rows['Reference2']['timer'],(0,19))
        self.assertFalse(reference_rows(lines,None))

    def test_find_rereads_missing_second_reference_before_scrolling_past_it(self):
        from conversation_auto import ConversationAuto
        flow=ConversationAuto.__new__(ConversationAuto)
        image=np.full((600,1000,3),245,np.uint8)
        cv2.fillPoly(image,[np.array([[552,246],[552,256],[560,251]])],(20,20,20))
        lines=[line('Conversation A',240,350),line('Spnaker 1 raforance',250,200),
               line('0:19/0:19',285,242),line('0:19/0:19',575,242)]
        flow.observe=Mock(return_value=(image,lines,{}))
        flow.scroll_page=Mock()
        flow.detector=Mock()
        offset=np.array([204,98])
        flow.detector.ui_lines.return_value=[
            ((quad-offset)*2,text,score)
            for quad,text,score in [line('Speaker 2 reference',540,200),line('0:19/0:19',575,242)]
        ]
        _,player=flow.find('Reference2')
        self.assertEqual(player['timer'],(19,19))
        self.assertEqual(player['button'],(552,246,9,11))
        flow.scroll_page.assert_not_called()

    def test_pause_bars_merged_into_timer_ocr_bounds(self):
        image=np.full((180,400,3),245,np.uint8)
        lines=[line('Speaker 1 reference',40,50),line('0:02/0:12',60,90,101,20)]
        cv2.rectangle(image,(66,94),(68,104),(20,20,20),-1)
        cv2.rectangle(image,(72,94),(74,104),(20,20,20),-1)
        rows=reference_rows(lines,image)
        self.assertEqual(rows['Reference1']['control'],'pause')
        self.assertEqual(rows['Reference1']['timer'],(2,12))

    def test_pause_letter_prefix_requires_actual_two_bar_pixels(self):
        image=np.full((180,400,3),245,np.uint8)
        lines=[line('Speaker 1 reference',40,50),line('I0:02/0:12',60,90,101,20)]
        self.assertFalse(reference_rows(lines,image))
        cv2.rectangle(image,(66,94),(68,104),(20,20,20),-1)
        self.assertFalse(reference_rows(lines,image))
        cv2.rectangle(image,(72,94),(74,104),(20,20,20),-1)
        rows=reference_rows(lines,image)
        self.assertEqual(rows['Reference1']['control'],'pause')
        self.assertEqual(rows['Reference1']['timer'],(2,12))

    def test_partial_reference_finishes_before_clean_full_capture(self):
        flow=Mock();flow.find.return_value=(None,{'timer':(4,19),'control':'play reference1'})
        capture_reference(flow,'Reference1')
        flow.click_player.assert_called_once()
        flow.wait_end.assert_called_once()
        flow.record.assert_called_once_with('Reference1')

    def test_unloaded_native_audio_is_started_once_before_full_replay(self):
        flow=Mock()
        flow.find.side_effect=[(None,{'timer':(0,0),'control':'play reference2'}),
            (None,{'timer':(0,0),'control':'play reference2'}),
            (None,{'timer':(2,15),'control':'pause'})]
        capture_reference(flow,'Reference2')
        flow.click_player.assert_called_once()
        flow.wait_end.assert_called_once()
        flow.record.assert_called_once_with('Reference2')

    def test_persona_form_rejects_standard_answers_and_unknown_before_input(self):
        mouse=Mock();snapshot=Mock()
        for answer in ({'speaker':'Unknown'},{'overall':'A'},{'speaker':'Both Good'}):
            with self.assertRaises(ValueError):
                fill_and_submit(None,snapshot,mouse,None,answer,Mock(),keys=('speaker',))
        snapshot.assert_not_called();mouse.click_box.assert_not_called()

    def test_persona_schema_requires_exactly_two_options(self):
        image=np.full((400,800,3),255,np.uint8)
        row={'key':'speaker','options':{'Response A':(400,200,80,20),'Response B':(510,200,80,20)}}
        screen={'rows':[row],'submit_boxes':[(600,350,100,20)]}
        with patch('conversation_form.read_rating_screen',return_value=screen):
            self.assertEqual(checked_screen(None,image,keys=('speaker',)),screen)
            with self.assertRaises(RuntimeError):checked_screen(None,image)
        row['options']['Both Good']=(600,200,80,20)
        with patch('conversation_form.read_rating_screen',return_value=screen):
            with self.assertRaises(RuntimeError):checked_screen(None,image,keys=('speaker',))


if __name__=='__main__':unittest.main()
