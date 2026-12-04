"""Bound fallback outputs remain model candidates, never fabricated approval."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from audio_lab.direct_overall_resolution import resolve,load
from tests.test_overall_delivery_bridge import OverallDeliveryBridgeTests

class DirectOverallResolutionTests(unittest.TestCase):
    def test_second_position_preference_is_reported_as_opposite_original_choices(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result,reviewer,call,calls=self.fixture(folder,('B','B'))
            row=resolve(folder,result,reviewer_factory=lambda:reviewer,call=call)
            self.assertEqual(row['failure_kind'],'judgment_conflict')
            self.assertEqual(row['mapped_order_choices'],['B','A'])
            self.assertTrue(row['position_sensitive_comparison'])
            self.assertEqual(row['choice'],'Unknown');self.assertIsNone(row['text'])
            self.assertEqual(calls,[])

    def fixture(self,folder,choices=('A','B')):
        result=OverallDeliveryBridgeTests().fixture(folder)
        reviewer=Mock();reviewer.ask.side_effect=[{
            'choice':choice,'text':'A keeps the joke light while B sounds stiff.' if index==0 else 'B keeps the joke light while A sounds stiff.',
            'coverage':{n:[{'start':0.,'end':4.}] for n in 'AB'}} for index,choice in enumerate(choices)]
        calls=[]
        def call(path,data=None,**kwargs):
            if path=='/api/generate':return {}
            calls.append(data)
            if 'supported_choice' in data.get('format',{}).get('properties',{}):
                return {'message':{'content':json.dumps({'supported_choice':'A','grounded':True})}}
            return {'message':{'content':json.dumps({'text':"A keeps the joke light, while B's replies sound a bit stiff."})}}
        return result,reviewer,call,calls

    def test_consistent_stronger_audio_candidate_reaches_existing_form_gate(self):
        from conversation_form import apply_listening_review,automatic_submission_allowed
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result,reviewer,call,calls=self.fixture(folder)
            row=resolve(folder,result,reviewer_factory=lambda:reviewer,call=call)
            self.assertEqual(row['state'],'ready');self.assertEqual(row['choice'],'A')
            result['overall_delivery_review']=row
            reviewed=load(folder,result,row)
            self.assertIsNotNone(reviewed);self.assertFalse(reviewed['quality_validation']['qualified'])
            revised,answers=apply_listening_review(result,{},reviewed)
            self.assertEqual(answers,{'overall':'A'})
            screen={'overall_only':True,'preference_scope':'spoken_delivery','rows':[{'key':'overall'}]}
            self.assertTrue(automatic_submission_allowed(revised,answers,screen,allow_candidates=True))
            self.assertFalse(automatic_submission_allowed(revised,answers,screen,allow_candidates=False))

    def test_order_conflict_never_receives_a_rationale_or_ready_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result,reviewer,call,calls=self.fixture(folder,('A','A'))
            row=resolve(folder,result,reviewer_factory=lambda:reviewer,call=call)
            self.assertEqual(row['state'],'unresolved');self.assertEqual(row['choice'],'Unknown')
            self.assertIsNone(row['text']);self.assertEqual(calls,[])

    def test_tampered_audio_or_partial_coverage_invalidates_bound_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result,reviewer,call,calls=self.fixture(folder)
            row=resolve(folder,result,reviewer_factory=lambda:reviewer,call=call)
            result['overall_delivery_review']=row
            damaged=copy.deepcopy(row);damaged['order_checks'][0]['coverage']['A'][0]['start']=1.
            result['overall_delivery_review']=damaged
            self.assertIsNone(load(folder,result,damaged))
            result['overall_delivery_review']=row
            (folder/'A.wav').write_bytes(b'changed')
            self.assertIsNone(load(folder,result,row))
