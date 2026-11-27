import unittest
from unittest.mock import Mock, patch
import numpy as np
from conversation_form import overall_only_form, matches_schema, KEYS, automatic_submission_allowed


class OverallOnlyFormTests(unittest.TestCase):
    def test_small_footer_is_reread_from_pixels_only_on_complete_compact_form(self):
        from conversation_form import reread_overall_submit
        image=np.full((800,1200,3),255,np.uint8)
        detector=Mock();quad=np.array([[800,100],[900,100],[900,130],[800,130]])
        self.lines=[(quad,text,score) for _,text,score in self.lines]
        detector.rating_lines.return_value=[(quad,'Submit ratings',.99)]
        self.screen['submit_boxes']=[]
        self.assertTrue(reread_overall_submit(detector,image,self.screen,self.lines))
        self.assertEqual(self.screen['submit_boxes'],[(400,674,50,15)])
        self.assertTrue(self.screen['overall_only'])
        for text in ('Subn','Submit another task'):
            self.screen['submit_boxes']=[];detector.rating_lines.return_value=[(quad,text,.99)]
            self.assertFalse(reread_overall_submit(detector,image,self.screen,self.lines))
        detector.rating_lines.reset_mock()
        self.assertFalse(reread_overall_submit(detector,image,self.screen,self.lines[:-1]))
        detector.rating_lines.assert_not_called()

    def test_general_overall_does_not_inherit_delivery_exclusion(self):
        from conversation_form import overall_form_answers
        result={'judgments':{'overall':{'judgment':'B'},'naturalness':{'judgment':'A'},
                             'responsiveness':{'judgment':'A'}}}
        self.assertEqual(overall_form_answers(result,{}, {'preference_scope':'conversation_overall'}),{'overall':'B'})
        self.assertEqual(overall_form_answers(result,{}, {'preference_scope':'spoken_delivery'}),{'overall':'A'})

    def test_verified_user_review_overrides_old_model_tie(self):
        from conversation_form import elo_delivery_answers
        result={'user_reviewed_overall':'A','judgments':{
            'naturalness':{'judgment':'Both Good'},'responsiveness':{'judgment':'Both Good'}}}
        screen={'overall_only':True,'rows':[{'key':'overall'}]}
        self.assertEqual(elo_delivery_answers(result,{}),{'overall':'A'})
        self.assertTrue(automatic_submission_allowed(result,{'overall':'A'},screen,allow_candidates=True))
        self.assertFalse(automatic_submission_allowed(result,{'overall':'Both Good'},screen,allow_candidates=True))

    def test_adequate_independent_tie_does_not_prove_equal_delivery(self):
        from conversation_form import elo_delivery_answers
        result={'judgments':{'naturalness':{'judgment':'Unknown','reason':'label_free_recording_rubrics',
            'evidence':[{'criterion':'naturalness','score':2,'uncertainty':'medium'} for _ in 'AB']},
            'responsiveness':{'judgment':'Both Good'}}}
        self.assertEqual(elo_delivery_answers(result,{}),{})
        result['judgments']['naturalness']['evidence'][0]['score']=-1
        self.assertEqual(elo_delivery_answers(result,{}),{})

    def test_delivery_preference_excludes_quality_and_identity(self):
        from conversation_form import elo_delivery_answers
        result={'judgments':{k:{'judgment':v} for k,v in
                {'naturalness':'Both Good','responsiveness':'B','overall':'A','human_a':'AI'}.items()}}
        self.assertEqual(elo_delivery_answers(result,{'overall':'A'}),{'overall':'B'})
        result['judgments']['naturalness']['judgment']='A'
        self.assertEqual(elo_delivery_answers(result,{'overall':'A'}),{})
        result['judgments']['responsiveness']['judgment']='Unknown'
        self.assertEqual(elo_delivery_answers(result,{}),{'overall':'A'})
        screen={'overall_only':True,'rows':[{'key':'overall'}]}
        self.assertTrue(automatic_submission_allowed(result,{'overall':'A'},screen,allow_candidates=True))
        self.assertFalse(automatic_submission_allowed(result,{'overall':'A'},screen))
        result['judgments']['naturalness']['uncertainty']='high'
        self.assertEqual(elo_delivery_answers(result,{}),{})

    def setUp(self):
        self.screen={'rows':[{'key':'overall'}],'submit_boxes':[(1,2,3,4)]}
        self.lines=[(None,t,1) for t in (
            'Compare the two conversations','Rationale for Overall Preference',
            '(minimum 50 characters)','Cannot evaluate this pair?')]

    def test_complete_elo_form(self):
        self.assertTrue(overall_only_form(self.screen,self.lines))
        self.screen['overall_only']=True
        self.assertTrue(matches_schema(self.screen,KEYS))
        self.assertTrue(matches_schema(self.screen,('overall',)))
        self.assertFalse(automatic_submission_allowed(
            {'state':'ready','validated_for_live_auto_submit':True},
            {'overall':'A'},self.screen))

    def test_live_fifty_character_ocr_ambiguity_keeps_complete_form(self):
        from conversation_form import rationale_minimum
        for minimum in ('50','5O','5o'):
            lines=[(q,t.replace('50',minimum),s) for q,t,s in self.lines]
            self.assertTrue(overall_only_form(self.screen,lines))
            self.assertEqual(rationale_minimum('minimum '+minimum+' characters'),50)
        self.assertEqual(rationale_minimum('minimum 1OO characters'),100)
        self.assertIsNone(rationale_minimum('minimum OO characters'))
        self.assertIsNone(rationale_minimum('minimum SO characters'))
        self.assertFalse(overall_only_form(self.screen,
            [(q,t.replace('50','1OO'),s) for q,t,s in self.lines]))

    def test_saved_live_form_location_lines_recognize_the_actual_limit(self):
        import json
        from pathlib import Path
        path=Path(__file__).parent/'fixtures/nov19_overall_limit_ocr.json'
        texts=json.loads(path.read_text(encoding='utf-8-sig'))
        self.assertTrue(any('5O characters' in text for text in texts))
        lines=[(None,text,.99) for text in texts]
        self.assertTrue(overall_only_form(self.screen,lines))

    def test_clipped_legacy_or_changed_instructions_do_not_pass(self):
        for index in range(len(self.lines)):
            self.assertFalse(overall_only_form(self.screen,self.lines[:index]+self.lines[index+1:]))
        self.assertFalse(overall_only_form(self.screen,self.lines+[(None,'Conversational naturalness',1)]))
        self.assertFalse(overall_only_form(self.screen,[(q,t.replace('50','100'),s) for q,t,s in self.lines]))
        self.assertFalse(matches_schema(self.screen,KEYS))

    def test_other_rows_or_missing_submit_rejected(self):
        self.screen['rows'].append({'key':'human_a'})
        self.assertFalse(overall_only_form(self.screen,self.lines))
        self.screen['rows'].pop();self.screen['submit_boxes']=[]
        self.assertFalse(overall_only_form(self.screen,self.lines))

    def test_review_mode_completes_reason_without_submitting(self):
        from conversation_form import fill_and_submit
        image=np.full((800,1200,3),255,np.uint8)
        screen={'overall_only':True,'rows':[{'key':'overall','options':{'A':(500,400,40,20)},
                'selection_state':'selected','selected':'A'}], 'submit_boxes':[(900,650,60,20)]}
        comment=Mock();submit=Mock();mouse=Mock()
        with patch('conversation_form.checked_screen',return_value=screen):
            fill_and_submit(None,lambda:image,mouse,(image,screen),
                            {'overall':'A','naturalness':'A'},submit,submit=False,before_ready=comment)
        comment.assert_called_once()
        submit.assert_not_called();mouse.click_box.assert_not_called()
