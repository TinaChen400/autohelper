"""Full seven-field routing/reasoning/fill contract; all inference/input virtual."""
import copy,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from conversation_schema import SEVEN,observed_profile
from conversation_form import observed_screen,fill_and_submit
from tests.test_seven_field_conversation import form_lines
from tests import test_overall_delivery_bridge as bridge

class FullSevenWorkflowTests(unittest.TestCase):
    def test_production_reference_entry_identifies_form_before_capture_and_uses_seven_analysis(self):
        from conversation_reference import run_reference
        with tempfile.TemporaryDirectory() as tmp:
            order=[];folder=Path(tmp)
            identity=[['prompt','12345678'],['run','12345']]
            flow=SimpleNamespace(folder=folder,identity=identity,allow_candidate_auto_submit=True,
                mouse=SimpleNamespace(interference_count=0),status=Mock(),send=Mock(),mark_phase=Mock(),
                ensure_listening_started=lambda:order.append('listen'),
                record=lambda n:order.append(n),analyze_and_fill=lambda:order.append('seven_analysis'))
            def identify(f):order.append('identify_form');return True
            with patch('conversation_reference.read_reference_schema',return_value=(('Reference1','Reference2'),[])), \
                 patch('conversation_reference.prepare_multifield_reference',side_effect=identify), \
                 patch('conversation_resume.same_question_recording_sources',return_value=[]), \
                 patch('conversation_reference.preflight_reference_review'), \
                 patch('conversation_reference.pause_dialogues_for_reference'), \
                 patch('conversation_reference.capture_reference',side_effect=lambda f,n:order.append(n)), \
                 patch('conversation_reference.restore_reference_analysis',side_effect=AssertionError('Old Persona route forbidden')):
                run_reference(flow)
            self.assertEqual(order,['identify_form','Reference1','Reference2','listen','A','B','seven_analysis'])

    def test_identify_seven_analyze_each_and_fill_mixed_answers_with_reason_before_submit(self):
        from audio_lab.five_field_review import finalize
        image=np.full((1000,1400,3),255,np.uint8)
        screen=observed_screen(image,form_lines())
        self.assertIsNotNone(screen)
        self.assertEqual(set(screen['dynamic_required_keys']),set(SEVEN))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=bridge.OverallDeliveryBridgeTests().fixture(folder)
            identity=json.loads((folder/'identity.json').read_text())
            inventory={'identity':identity,'schema_guard_complete':True,'required_keys':list(SEVEN),
                'rating_items':[{'key':r['key'],'options':list(r['options'])} for r in screen['rows']],
                'rationale_required':True,'preference_scope':'conversation_overall'}
            result['task_profile']=observed_profile(inventory,identity)
            result['judgments']={k:{'judgment':'Unknown'} for k in SEVEN}
            decisions={'responsiveness':'A','naturalness':'B','overall':'B','pronunciation':'Both Good'}
            reason='B has a warmer reply and fewer long pauses, so the chat feels easier to follow.'
            seen=[]
            def evaluate(folder,comparison,**kwargs):
                key=kwargs['criterion'];seen.append(key)
                self.assertEqual(comparison['task_profile']['required_answers'],['overall'])
                return {'choice':decisions[key],'text':reason if key=='overall' else 'Separate '+key+' evidence.',
                        'order_consistent':True}
            source={'inputs':{n:{'sha256':result['audio_sha256'][n]} for n in 'AB'}}
            candidates={'candidates':{'A':{'judgment':'human','reason':'source A'},'B':{'judgment':'AI','reason':'source B'}}}
            with patch('audio_lab.reference_conversation_evidence.bound_choice',return_value=('A','reference-digest')), \
                 patch('audio_lab.five_field_review.evaluate',side_effect=evaluate), \
                 patch('audio_lab.source_policy.apply_profile',return_value=candidates), \
                 patch('audio_lab.conversation_judge.audio_input',return_value=None), \
                 patch('audio_lab.source_activity.speech_evidence',return_value={}), \
                 patch('audio_lab.source_activity.guard_candidate',side_effect=lambda c,e:c):
                revised=finalize(folder,result,source_report=source,call=Mock())
            self.assertEqual(set(seen),set(decisions));self.assertEqual(len(seen),4)
            answers=revised['five_field_review']['answers']
            self.assertEqual(answers,{**decisions,'speaker':'A','human_a':'真人','human_b':'AI'})
            # Exercise real fill order/readback/commit using virtual selections.
            state=copy.deepcopy(screen);state['submit_enabled']=False
            for row in state['rows']:row.update(selection_state='none',selected=None)
            rationale=[];clicked=[];commits=[]
            def scan(*args,**kwargs):
                state['submit_enabled']=len(clicked)==7 and bool(rationale)
                return copy.deepcopy(state)
            def click(box,shape,before_press,**kwargs):
                before_press()
                x,y,w,h=box;cx=x+w/2;cy=y+h/2
                for row in state['rows']:
                    for option,(bx,by,bw,bh) in row['options'].items():
                        if bx<=cx<=bx+bw and by<=cy<=by+bh:
                            row.update(selection_state='selected',selected=option);clicked.append(row['key']);return
                self.assertTrue(rationale);self.assertEqual(len(commits),1)
            def fill_reason(*args):
                self.assertEqual(len(clicked),7)
                rationale.append(revised['five_field_review']['text'])
            mouse=Mock(interference_count=0);mouse.click_box.side_effect=click
            with patch('conversation_form.checked_screen',side_effect=scan), \
                 patch('conversation_form.check_bound'),patch('conversation_form.control_box',return_value=None):
                fill_and_submit(None,lambda:image,mouse,(image,screen),answers,lambda:commits.append('attempt'),
                    submit=True,before_ready=fill_reason)
            self.assertEqual(set(clicked),set(SEVEN));self.assertEqual(len(clicked),7)
            self.assertEqual(rationale,[reason]);self.assertEqual(commits,['attempt'])

    def test_unknown_reference_inventory_cannot_become_old_persona_task(self):
        from conversation_reference import prepare_multifield_reference
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'task_variant.json').write_text('{}')
            flow=SimpleNamespace(folder=folder,event=SimpleNamespace(is_set=lambda:False),
                grab=Mock(return_value=(np.zeros((10,10,3),np.uint8),None)),hwnd=1,detector=Mock())
            with patch('conversation_form_prefetch.prepare'), \
                 patch('conversation_form.checked_screen',side_effect=RuntimeError('Incomplete seven rows')):
                with self.assertRaisesRegex(RuntimeError,'Incomplete'):prepare_multifield_reference(flow)
