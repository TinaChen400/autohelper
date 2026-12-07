import json,tempfile,unittest
from unittest.mock import Mock
from pathlib import Path
from v2_rationale_repair import repair
from v2_single_comparison import validate

class RepairTests(unittest.TestCase):
    def test_audience_effect_clause_is_removed_but_observed_question_scope_is_kept(self):
        from v2_rationale_repair import grounded_polish
        self.candidate['choice']='B'
        self.packet['recordings']['B']['facts'][0]['text']='B uses emphasis shifts, particularly in the questions.'
        source="B uses varied rhythm and slight emphasis shifts, making it sound more engaging and interactive compared to A's steady, academic tone."
        cleaned=grounded_polish(source,self.candidate,self.packet)
        self.assertNotIn('engaging',cleaned);self.assertIn('particularly in the questions',cleaned)
        self.assertIn("A's steady, academic tone",cleaned)
        self.assertEqual(grounded_polish('B is not engaging.',self.candidate,self.packet),'B is not engaging.')
    def test_saved_current_question_generic_reason_is_fixed_without_new_choice(self):
        data=json.loads((Path(__file__).parent/'fixtures/dec06_v2_rationale_style/real_style_failure.json').read_text(encoding='utf-8'))
        def answer(path,payload=None,**kwargs):
            if path=='/api/chat':return data['rewrite']['response']
            return {'models':[data['rewrite']['runtime']]}
        call=Mock(side_effect=answer)
        with tempfile.TemporaryDirectory() as root:
            result=repair(root,data['candidate'],data['packet'],data['audio_sha256'],call,validate,data['rewrite']['runtime']['name'])
        from v2_reason_style import normalize
        self.assertEqual(result['text'],normalize(data['candidate']['text'],data['candidate']['choice']))
        for key in ('choice','evidence','comparison','uncertainty'):self.assertEqual(result[key],data['candidate'][key])
        self.assertEqual(sum(c.args[0]=='/api/chat' for c in call.call_args_list),0)
    def test_polish_removes_only_redundant_modifier_not_negation_or_sole_trait(self):
        from v2_rationale_repair import polish
        self.assertEqual(polish('B has an engaging, inquisitive rhythm.'),'B has an inquisitive rhythm.')
        self.assertEqual(polish('B has an engaging, conversational rhythm.'),'B has a conversational rhythm.')
        for text in ('B is not engaging.','B is more engaging.','B is engaging.'):
            self.assertEqual(polish(text),text)
    def setUp(self):
        self.packet={'recordings':{n:{'facts':[{'id':0,'text':t,'source':'direct_audio_note'}]} for n,t in
            [('A','A pauses to structure the explanation with a steady pace.'),('B','B stresses the questions and uses a varied rhythm.') ]}}
        self.candidate={'comparison':'A has a steady explanatory pace while B stresses the questions. Both styles fit this conversation.',
            'evidence':{n:{'fact_id':0} for n in 'AB'},'choice':'Both Good','uncertainty':'low',
            'text':'Both versions have strengths: A is clear and structured, B is interactive and engaging.'}
        self.text="A keeps a steady pace, while B puts more stress on the questions."
    def test_only_text_is_generated_and_choice_evidence_are_locked(self):
        self.candidate.update(choice='A',text='Both keep a steady rhythm, without a clear overall edge.')
        calls=[]
        def call(path,data=None,**kwargs):
            calls.append((path,data))
            return {'message':{'content':json.dumps({'text':self.text})}} if path=='/api/chat' else {'models':[{'name':'fixed','size':10,'size_vram':10}]}
        with tempfile.TemporaryDirectory() as root:
            result=repair(root,self.candidate,self.packet,{'A':'aa','B':'bb'},call,validate,'fixed')
            for key in ('choice','evidence','comparison','uncertainty'):self.assertEqual(result[key],self.candidate[key])
            self.assertEqual(list(calls[0][1]['format']['properties']),['text'])
            self.assertFalse(json.loads((Path(root)/'v2_rationale_rewrite.json').read_text())['choice_recomputed'])
    def test_insufficient_or_invalid_decision_cannot_be_rescored_by_rewriter(self):
        self.candidate.update(choice='Unknown',uncertainty='high');call=Mock()
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):repair(root,self.candidate,self.packet,{'A':'aa','B':'bb'},call,validate,'fixed')
        call.assert_not_called()
    def test_extra_choice_field_or_invalid_rewrite_is_not_retried(self):
        self.candidate.update(choice='A',text='Both keep a steady rhythm, without a clear overall edge.')
        for response in [{'text':self.text,'choice':'A'},{'text':self.candidate['text']}]:
            def answer(path,*args,**kwargs):
                if path=='/api/ps':return {'models':[{'name':'fixed','size':10,'size_vram':10}]}
                return {'message':{'content':json.dumps(response)}}
            call=Mock(side_effect=answer)
            with tempfile.TemporaryDirectory() as root:
                with self.assertRaises(ValueError):repair(root,self.candidate,self.packet,{'A':'aa','B':'bb'},call,validate,'fixed')
            self.assertEqual(sum(c.args[0]=='/api/chat' for c in call.call_args_list),1)
