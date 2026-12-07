import json,tempfile,unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock,patch
from v2_rationale_repair import repair,rationale_conflict,grounded_fit_reason
from v2_single_comparison import validate,evaluate,load

class LockedReasonTests(unittest.TestCase):
 def setUp(self):
  self.data=json.loads((Path(__file__).parent/'fixtures/dec07_v2_locked_reason/evidence.json').read_text(encoding='utf-8'))
 def test_actual_contradictory_reason_becomes_grounded_without_model_call(self):
  data=self.data;call=Mock(side_effect=AssertionError('no new model'))
  with tempfile.TemporaryDirectory() as tmp:
   row=repair(tmp,data['candidate'],data['packet'],data['audio_sha256'],call,validate,'fixed')
   proof=json.loads((Path(tmp)/'v2_rationale_rewrite.json').read_text(encoding='utf-8'))
  self.assertEqual(row['choice'],'A');self.assertEqual(row['evidence'],data['candidate']['evidence'])
  self.assertEqual(row['text'],"A's questioning opening fits the playful tone, so I'd pick A.")
  self.assertEqual(proof['rewrite_count'],0);call.assert_not_called()
 def test_explicit_tie_and_opposite_only_rewrite_are_rejected(self):
  self.assertTrue(rationale_conflict(self.data['candidate']['text'],'A'))
  bad=json.loads(self.data['failed_rewrite']['response']['message']['content'])['text']
  self.assertTrue(rationale_conflict(bad,'A'))
  candidate=deepcopy(self.data['candidate']);candidate['text']=bad
  with self.assertRaisesRegex(ValueError,'方向不一致'):validate(candidate,self.data['packet'],self.data['audio_sha256'])
  self.assertFalse(rationale_conflict('A is less smooth than B, but its tone fits the playful opening better.','A'))
  self.assertFalse(rationale_conflict('Both use clear pauses with no clear overall edge.','Both Good'))
  self.assertFalse(rationale_conflict('There is no clear winner on pauses, but A fits the playful opening better.','A'))
 def test_relaxed_wording_still_rejects_wrong_choice_and_field_minimum(self):
  from v2_reason_style import input_valid
  self.assertTrue(input_valid('B is engaging and consistent, which makes the whole recording effective.','B'))
  self.assertFalse(input_valid('I prefer A because the pace sounds clear and steady throughout.','B'))
  self.assertFalse(input_valid('B sounds good.','B'))
  candidate=deepcopy(self.data['candidate']);candidate['evidence']['A']['fact_id']=999
  with self.assertRaises(ValueError):validate(candidate,self.data['packet'],self.data['audio_sha256'])
 def test_unobserved_fit_clause_is_never_used(self):
  candidate=deepcopy(self.data['candidate'])
  candidate['text']="A's soothing whispers fit the dramatic tone, while B is clear."
  self.assertIsNone(grounded_fit_reason(candidate,self.data['packet']))
 def test_production_evaluate_and_strict_load_preserve_locked_choice_and_proof(self):
  data=self.data;result={'inference_device':'cuda','task_profile':{'id':'multiturn_conversation_elo_delivery',
   'required_answers':['overall'],'scope':'spoken_delivery'}}
  calls=[]
  def call(path,payload=None,**kwargs):
   calls.append(path)
   if path=='/api/tags':return {'models':[{'name':'qwen2.5:14b','digest':'test'}]}
   if path=='/api/ps':return {'models':[{'name':'qwen2.5:14b','digest':'test','size':10,'size_vram':10}]}
   if path=='/api/chat':return data['response']
   return {}
  with tempfile.TemporaryDirectory() as tmp,patch('v2_single_comparison.applicable',return_value=True),\
       patch('v2_single_comparison.sources',return_value=(data['identity'],data['audio_sha256'],'notes','phrase',data['packet'])):
   row=evaluate(tmp,result,call=call)
   self.assertEqual(row['state'],'ready');self.assertEqual(row['choice'],'A')
   self.assertEqual(calls.count('/api/chat'),1);self.assertEqual(row['rationale_rewrite_count'],0)
   self.assertIsNotNone(load(tmp,{**result,'overall_delivery_review':row}))
   p=Path(tmp)/'v2_rationale_rewrite.json';p.write_text('{}',encoding='utf-8')
   self.assertIsNone(load(tmp,{**result,'overall_delivery_review':row}))
