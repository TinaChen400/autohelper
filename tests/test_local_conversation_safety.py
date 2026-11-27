import copy
import unittest
from unittest.mock import Mock,patch
from audio_lab.local_reasoner import compare
from audio_lab.conversation_quality_status import benchmark_passed,benchmark_screen


class LocalSafetyTests(unittest.TestCase):
    def test_cloud_or_unknown_model_rejected_before_network(self):
        with patch('audio_lab.local_reasoner.request') as request:
            for model in ('minimax-m2.5:cloud','arbitrary:latest'):
                with self.assertRaises(ValueError):compare({},model=model)
            request.assert_not_called()

    def test_uncertified_start_allows_recommendations_with_manual_submit(self):
        from conversation_auto import start_conversation
        app=Mock();app.conversation_test_before_submit=False
        with patch('audio_lab.conversation_quality_status.quality_status',return_value={'qualified':False}):
            start_conversation(app)
        app.select_window.assert_called_once();app.start_task.assert_called_once()
        app.activate.assert_not_called()

    def test_benchmark_recomputes_orders_and_rejects_duplicate_pairs(self):
        pairs=[]
        for i in range(8):
            for criterion in ('responsiveness','naturalness','overall'):
                orders={}
                for order,choice in (('clean_first','A'),('clean_second','B')):
                    orders[order]={'choice':choice,'result':{'model':'qwen3:8b','model_digest':'digest','local_only':True,
                        'judgments':{criterion:{'judgment':choice}}}}
                pairs.append({'conversation':str(i),'criterion':criterion,'orders':orders})
        bench={'pairs':pairs,'total_pairs':24,'correct_pairs':24,'all_passed':True}
        self.assertTrue(benchmark_passed(bench,'digest'))
        changed=copy.deepcopy(bench);changed['pairs'][0]['orders']['clean_second']['choice']='A'
        self.assertFalse(benchmark_passed(changed,'digest'))
        changed=copy.deepcopy(bench);changed['pairs'][-1]=copy.deepcopy(changed['pairs'][0])
        self.assertFalse(benchmark_passed(changed,'digest'))
        self.assertFalse(benchmark_passed(bench,'changed_weights'))

    def test_empty_generation_has_one_format_retry_and_never_invents_a_choice(self):
        tags={'models':[{'name':'qwen3:8b','digest':'digest'}]}
        empty={'message':{'content':''},'total_duration':1,'eval_count':2300}
        with patch('audio_lab.local_reasoner.request',side_effect=[tags,empty,empty,tags]) as request:
            result=compare({},criteria=('overall',))
        self.assertEqual(result['judgments']['overall']['judgment'],'Unknown')
        self.assertTrue(result['protocol_exhausted'])
        self.assertEqual(result['generation_attempts'],2)
        self.assertEqual(sum(c.args[0]=='/api/chat' for c in request.call_args_list),2)

    def test_duplicate_response_fields_are_rejected(self):
        from audio_lab.local_reasoner import parse_reply
        with self.assertRaises(ValueError):parse_reply('{"overall":{},"overall":{}}',('overall',))
