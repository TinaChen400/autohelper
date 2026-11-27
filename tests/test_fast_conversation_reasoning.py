import json,unittest
from unittest.mock import patch
from audio_lab.local_reasoner import compare

class FastReasoningTests(unittest.TestCase):
 def test_short_profile_keeps_schema_and_local_order_checks_without_thinking_tokens(self):
  tags={'models':[{'name':'qwen3:8b','digest':'weights'}]}
  reply={'message':{'content':json.dumps({'overall':{'judgment':'A','reason':'Smoother flow.','uncertainty':'medium'}})},
         'total_duration':1000000000,'eval_count':20}
  with patch('audio_lab.local_reasoner.request',side_effect=[tags,reply,tags]) as request:
   result=compare({'measured_audio_evidence':'local evidence'},criteria=('overall',),thinking=False)
  payload=request.call_args_list[1].args[1]
  self.assertFalse(payload['think'])
  self.assertEqual(payload['options']['num_predict'],650)
  self.assertEqual(set(payload['format']['properties']),{'overall'})
  self.assertEqual(result['judgments']['overall']['judgment'],'A')
  self.assertTrue(result['local_only']);self.assertFalse(result['direct_audio_listening'])

 def test_context_exhaustion_retry_increases_context_not_only_output_limit(self):
  tags={'models':[{'name':'qwen3:8b','digest':'weights'}]}
  exhausted={'message':{'content':'{"'},'done_reason':'length','eval_count':1}
  valid={'message':{'content':json.dumps({'overall':{'judgment':'B','reason':'Evidence favors B.','uncertainty':'medium'}})}}
  contexts=[]
  def request(path,data=None,**kwargs):
   if path=='/api/tags':return tags
   contexts.append(data['options']['num_ctx'])
   return exhausted if len(contexts)==1 else valid
  with patch('audio_lab.local_reasoner.request',side_effect=request):
   result=compare({},criteria=('overall',),thinking=False)
  self.assertEqual(contexts,[16384,32768])
  self.assertEqual(result['judgments']['overall']['judgment'],'B')
