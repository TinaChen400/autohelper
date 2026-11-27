"""Seven-row reference form regression, with mocked model/UI operations only."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np

from conversation_schema import SEVEN,supported,observed_profile
from conversation_form import bind_dynamic_form,bind_rationale_requirements,automatic_submission_allowed
from rating_reader import dimension_key,dimensions_from_lines
from tests import test_overall_delivery_bridge as bridge


def line(text,x,y,w=280):
    return (np.array([[x,y],[x+w,y],[x+w,y+20],[x,y+20]]),text,.99)


def form_lines():
    labels=['Speaker Similarity','Pronunciation & Clarity','Responsiveness to the Other Speaker',
            'Conversational Naturalness','Overall Preference','Conversation A: human or AI?',
            'Conversation B: human or AI?']
    lines=[]
    for i,label in enumerate(labels):
        y=100+i*90
        lines.append(line(label,60,y))
        values=['Human recording','AI-generated'] if i>=5 else ['Conversation A','Conversation B','Both Good','Both Bad']
        for j,value in enumerate(values):lines.append(line(value,650+j*155,y,140))
        if i==0:lines.append(line('N/A',580,y,55))
    lines.extend([line('Rationale for Overall Preference (minimum 50 characters)',60,550,520),
                  line('Submit ratings',1100,900,150)])
    return lines


class SevenFieldTests(unittest.TestCase):
    def test_reference_inputs_alone_do_not_claim_rationale_is_unnecessary(self):
        from compact_ui import show_conversation_result
        app=SimpleNamespace(conversation_table=Mock(),result_context=Mock(),human_status=Mock(),rationale_preview=Mock())
        show_conversation_result(app,{'variant':'reference_inputs_pending_form','required_keys':[],
            'judgments':{},'rationale_preview':'正在核对评分表，理由要求尚未确认。'})
        app.rationale_preview.set.assert_called_once_with('正在核对评分表，理由要求尚未确认。')
        self.assertNotIn('已生成',app.human_status.set.call_args.args[0])

    def test_seven_form_routes_to_complete_audio_notes(self):
        from audio_lab.conversation_pipeline import run_for_question
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);identity=[['prompt','12345678'],['run','12345']]
            (folder/'identity.json').write_text(json.dumps(identity))
            (folder/'question_instructions.json').write_text(json.dumps({'identity':identity,
                'schema_guard_complete':True,'required_keys':list(SEVEN),'rationale_required':True,
                'rating_items':[{'key':k} for k in SEVEN],'lines':[]}))
            with patch('audio_lab.direct_delivery_notes.run',return_value={'test':'seven'}) as notes, \
                    patch('audio_lab.conversation_pipeline.run') as legacy:
                self.assertEqual(run_for_question(folder),{'test':'seven'})
            notes.assert_called_once_with(folder)
            legacy.assert_not_called()

    def test_virtual_seven_form_fills_every_row_and_submits_once(self):
        from conversation_form import fill_and_submit
        image=np.full((1000,1400,3),255,np.uint8);clicked=[];attempts=[]
        rows=dimensions_from_lines(form_lines(),image.shape)
        for row in rows:row.update(selected=None,selection_state='none')
        screen={'rows':rows,'submit_boxes':[(1100,900,150,25)],'submit_enabled':False,
                'dynamic_schema_complete':True,'dynamic_required_keys':list(SEVEN)}
        answers={k:'A' for k in SEVEN};answers.update(human_a='真人',human_b='AI')
        def scan(*args,**kwargs):
            screen['submit_enabled']=all(r['selected'] for r in rows)
            return copy.deepcopy(screen)
        class Mouse:
            def wait(self,*args):pass
            def move(self,*args,**kwargs):pass
            def click_box(self,box,shape,before_press,**kwargs):
                before_press();cx=box[0]+box[2]/2;cy=box[1]+box[3]/2
                for row in rows:
                    for name,(x,y,w,h) in row['options'].items():
                        if x<=cx<=x+w and y<=cy<=y+h:
                            row.update(selected=name,selection_state='selected');clicked.append(row['key']);return
                clicked.append('submit')
        with patch('conversation_form.checked_screen',side_effect=scan):
            fill_and_submit(None,lambda:image,Mouse(),(image,copy.deepcopy(screen)),answers,lambda:attempts.append(1))
        self.assertEqual(clicked,list(SEVEN)+['submit'])
        self.assertEqual(attempts,[1])

    def test_seven_dashboard_keeps_rationale_required_and_shows_new_rows(self):
        from compact_ui import show_conversation_result
        app=SimpleNamespace(conversation_table=Mock(),result_context=Mock(),human_status=Mock(),
            conversation_summary=Mock(),top_result=Mock(),rationale_preview=Mock(),status=Mock())
        show_conversation_result(app,{'variant':'reference_conversation_seven','required_keys':list(SEVEN),
            'judgments':{k:{'judgment':'A'} for k in SEVEN},'rationale_preview':'需要至少50字符的理由'})
        app.rationale_preview.set.assert_called_once_with('需要至少50字符的理由')
        self.assertEqual({call.args[0] for call in app.conversation_table.item.call_args_list},set(SEVEN))

    def test_screenshot_labels_include_seven_distinct_known_criteria(self):
        self.assertEqual(dimension_key('Pronunciation & Clarity *'),'pronunciation')
        rows=dimensions_from_lines(form_lines(),(1000,1400,3),include_unrecognized=True)
        self.assertEqual([r['key'] for r in rows],list(SEVEN))
        self.assertIn('N/A',rows[0]['options'])

    def test_only_complete_seven_inventory_can_extend_known_forms(self):
        self.assertTrue(supported(SEVEN))
        self.assertFalse(supported(SEVEN[:-1]))
        self.assertFalse(supported(('speaker',)))
        self.assertFalse(supported(SEVEN+('emotion',)))
        identity=[['prompt','12345678'],['run','12345']]
        data={'identity':identity,'schema_guard_complete':True,'required_keys':list(SEVEN),
              'rating_items':[{'key':k,'options':[]} for k in SEVEN],'rationale_required':True}
        self.assertEqual(observed_profile(data,identity)['required_answers'],list(SEVEN))
        self.assertIsNone(observed_profile(data,[['prompt','87654321'],['run','12345']]))

    def test_seven_form_requires_visible_rationale_and_all_rows(self):
        image=np.full((1000,1400,3),255,np.uint8)
        screen={'rows':dimensions_from_lines(form_lines(),image.shape),'submit_boxes':[(1100,900,150,20)]}
        bind_rationale_requirements(screen,form_lines())
        bind_dynamic_form(screen,image,form_lines())
        self.assertTrue(screen['dynamic_schema_complete'])
        self.assertEqual(screen['rationale_minimum_characters'],50)
        broken={**screen,'dynamic_schema_complete':False,'rationale_required':False}
        bind_dynamic_form(broken,image,[])
        self.assertFalse(broken['dynamic_schema_complete'])

    def test_reference_route_uses_shared_analysis_instead_of_single_speaker_fill(self):
        from conversation_reference import prepare_multifield_reference
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'task_variant.json').write_text('{"identity_backend":"wavlm_speaker_verification_v1"}')
            flow=SimpleNamespace(folder=folder,event=Mock(),send=Mock(),status=Mock(),
                prefetched_form=(None,{'rows':[{'key':k} for k in SEVEN],'dynamic_schema_complete':True}))
            with patch('conversation_form_prefetch.prepare'):
                self.assertTrue(prepare_multifield_reference(flow))
            variant=json.loads((folder/'task_variant.json').read_text())
            self.assertEqual(variant['variant'],'reference_conversation_seven')
            self.assertTrue(variant['rationale_required'])
            self.assertEqual(flow.send.call_args.args[1]['required_keys'],list(SEVEN))

    def test_all_seven_candidates_require_independent_pronunciation_and_bound_reference(self):
        from audio_lab.five_field_review import finalize,load_review
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=bridge.OverallDeliveryBridgeTests().fixture(folder)
            result['task_profile'].update(required_answers=list(SEVEN),scope='conversation_overall',rationale_required=True)
            result['judgments']={k:{'judgment':'Unknown'} for k in SEVEN}
            source={'inputs':{n:{'sha256':result['audio_sha256'][n]} for n in 'AB'}}
            candidates={'candidates':{n:{'judgment':'human' if n=='A' else 'AI','reason':'test'} for n in 'AB'}}
            with patch('audio_lab.reference_conversation_evidence.bound_choice',return_value=('B','bound-reference-digest')), \
                    patch('audio_lab.source_policy.apply_profile',return_value=candidates), \
                    patch('audio_lab.conversation_judge.audio_input',return_value=None), \
                    patch('audio_lab.source_activity.speech_evidence',return_value={}), \
                    patch('audio_lab.source_activity.guard_candidate',side_effect=lambda c,e:c):
                revised=finalize(folder,result,source_report=source,call=bridge.OverallDeliveryBridgeTests().service(['A','B']*4))
                self.assertEqual(set(revised['judgments']),set(SEVEN))
                self.assertEqual(revised['judgments']['speaker']['judgment'],'B')
                self.assertIn('pronunciation',revised['five_field_review']['reviews'])
                self.assertIsNotNone(load_review(folder,revised))
                with patch('audio_lab.reference_conversation_evidence.bound_choice',return_value=('Unknown',None)):
                    self.assertIsNone(load_review(folder,revised))
            screen={'rows':[{'key':k} for k in SEVEN],'dynamic_schema_complete':True,
                    'dynamic_required_keys':list(SEVEN),'rationale_required':True}
            answers=revised['five_field_review']['answers']
            self.assertTrue(automatic_submission_allowed(revised,answers,screen,allow_candidates=True))
            broken=copy.deepcopy(revised)
            broken['five_field_review']['reviews']['pronunciation']['order_consistent']=False
            self.assertFalse(automatic_submission_allowed(broken,answers,screen,allow_candidates=True))


if __name__=='__main__':unittest.main()
