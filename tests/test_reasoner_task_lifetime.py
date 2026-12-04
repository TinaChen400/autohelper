"""Exercise production scoring through its real request wrapper, without a model."""
import io,json,tempfile,unittest,threading
from pathlib import Path
from unittest.mock import Mock,patch
from audio_lab.local_reasoner import request,retain_model_for_task
from audio_lab.overall_delivery_review import evaluate,load_review
from tests import test_overall_delivery_bridge as bridge_fixtures


class ReasonerTaskLifetimeTests(unittest.TestCase):
    def server(self):
        state={'alive':False,'requests':[],'comparisons':0}
        def open_request(req,timeout):
            path=req.full_url.split(':11434')[-1]
            data=json.loads(req.data) if req.data else None
            state['requests'].append((path,data))
            if path=='/api/tags':reply={'models':[{'name':'qwen2.5:14b','digest':'test-model'}]}
            elif path=='/api/ps':
                reply={'models':[{'name':'qwen2.5:14b','digest':'test-model','size':100,'size_vram':100,'context_length':8192}] if state['alive'] else []}
            elif path=='/api/generate':state['alive']=False;reply={}
            elif path=='/api/chat':
                state['alive']=data.get('keep_alive')!=0 and not state.get('force_unload',False)
                if 'text' in data['format']['properties']:
                    value={'text':'Both keep the phrases connected, with short pauses that fit the words.' if state.get('tie') else
                           'A keeps the phrases connected, while B breaks up the thought.'}
                else:
                    value={'choice':'Both Good' if state.get('tie') else 'A' if state['comparisons']==0 else 'B','uncertainty':'low',
                           'evidence':{n:{'fact_id':0} for n in 'AB'},
                           'comparison':'Connected phrasing contrasts with abrupt phrase interruptions in the supplied observations.'}
                    state['comparisons']+=1
                reply={'message':{'content':json.dumps(value)}}
            else:raise AssertionError(path)
            response=Mock();response.__enter__=Mock(return_value=io.StringIO(json.dumps(reply)))
            response.__exit__=Mock(return_value=False)
            return response
        opener=Mock();opener.open.side_effect=open_request
        return opener,state

    def test_comparison_rationale_and_gpu_check_share_a_resident_model_then_unload(self):
        opener,state=self.server()
        with tempfile.TemporaryDirectory() as temp,patch('audio_lab.local_reasoner.urllib.request.build_opener',return_value=opener):
            folder=Path(temp);result=bridge_fixtures.OverallDeliveryBridgeTests().fixture(folder);result['inference_device']='cuda'
            row=evaluate(folder,result)
        self.assertEqual(row['state'],'ready')
        self.assertEqual(row['choice'],'A')
        chats=[d for path,d in state['requests'] if path=='/api/chat']
        self.assertEqual(len(chats),3)
        self.assertTrue(all(d['keep_alive']=='3m' for d in chats))
        self.assertEqual(state['requests'][-1][1]['keep_alive'],0)
        self.assertFalse(state['alive'])

    def test_verified_tie_can_be_loaded_without_another_audio_model(self):
        from audio_lab.paired_preference_check import PROTOCOL,source_hash
        opener,state=self.server();state['tie']=True
        with tempfile.TemporaryDirectory() as temp,patch('audio_lab.local_reasoner.urllib.request.build_opener',return_value=opener):
            folder=Path(temp);result=bridge_fixtures.OverallDeliveryBridgeTests().fixture(folder);result['inference_device']='cuda'
            for name in 'AB':result['audio_notes'][name][0]['text']='The phrases stay connected, with short pauses that fit the words.'
            (folder/'direct_audio_sections.json').write_text(json.dumps(result['audio_notes']),encoding='utf-8')
            checks={order:{'choice':'Both Good','coverage':{n:[{'start':0.,'end':4.}] for n in 'AB'}} for order in ('AB','BA')}
            (folder/'paired_audio_tie_check.json').write_text(json.dumps({'protocol':PROTOCOL,'state':'complete',
                'audio_sha256':result['audio_sha256'],'model_source_sha256':source_hash(),
                'speaker_mode':'two_speaker','preference_scope':'spoken_delivery','order_checks':checks}),encoding='utf-8')
            row=evaluate(folder,result);result['overall_delivery_review']=row
            self.assertEqual(row['state'],'ready');self.assertEqual(row['choice'],'Both Good')
            self.assertIsNotNone(load_review(folder,result))
            # Actual invalidated evidence must still prevent reuse.
            (folder/'paired_audio_tie_check.json').write_text('{}',encoding='utf-8')
            self.assertIsNone(load_review(folder,result))

    def test_original_single_overall_does_not_require_an_extra_audio_audit(self):
        opener,state=self.server();state['tie']=True
        with tempfile.TemporaryDirectory() as temp,patch('audio_lab.local_reasoner.urllib.request.build_opener',return_value=opener):
            folder=Path(temp);result=bridge_fixtures.OverallDeliveryBridgeTests().fixture(folder);result['inference_device']='cuda'
            result['task_profile'].update(id='multiturn_conversation_elo_delivery',question_variant='overall_preference_with_delivery_rationale')
            for name in 'AB':result['audio_notes'][name][0]['text']='The phrases stay connected, with short pauses that fit the words.'
            (folder/'direct_audio_sections.json').write_text(json.dumps(result['audio_notes']),encoding='utf-8')
            row=evaluate(folder,result);result['overall_delivery_review']=row
            self.assertEqual(row['state'],'ready');self.assertEqual(row['choice'],'Both Good')
            self.assertIsNone(row['tie_audio_check'])
            self.assertIsNotNone(load_review(folder,result))
            self.assertFalse((folder/'paired_audio_tie_check.json').exists())

    def test_task_scope_restores_immediate_unload_after_exception_and_nesting(self):
        opener,state=self.server()
        payload={'model':'qwen2.5:14b','keep_alive':'3m','format':{'properties':{'text':{}}}}
        with patch('audio_lab.local_reasoner.urllib.request.build_opener',return_value=opener):
            with self.assertRaises(ValueError),retain_model_for_task():
                with retain_model_for_task():request('/api/chat',payload)
                request('/api/chat',payload)
                raise ValueError('test')
            request('/api/chat',payload)
        self.assertEqual([d['keep_alive'] for _,d in state['requests']],['3m','3m',0])
        self.assertEqual(payload['keep_alive'],'3m')

    def test_actual_missing_gpu_residency_still_stops_instead_of_faking_success(self):
        opener,state=self.server();state['force_unload']=True
        with tempfile.TemporaryDirectory() as temp,patch('audio_lab.local_reasoner.urllib.request.build_opener',return_value=opener):
            folder=Path(temp);result=bridge_fixtures.OverallDeliveryBridgeTests().fixture(folder);result['inference_device']='cuda'
            with self.assertRaisesRegex(RuntimeError,'未完整驻留 GPU'):evaluate(folder,result)
        self.assertFalse(state['alive'])

    def test_unrelated_thread_does_not_inherit_model_residency(self):
        opener,state=self.server()
        payload={'model':'qwen2.5:14b','keep_alive':'3m','format':{'properties':{'text':{}}}}
        with patch('audio_lab.local_reasoner.urllib.request.build_opener',return_value=opener):
            with retain_model_for_task():
                worker=threading.Thread(target=lambda:request('/api/chat',payload));worker.start();worker.join()
                request('/api/chat',payload)
            request('/api/chat',payload)
        self.assertEqual([d['keep_alive'] for _,d in state['requests']],[0,'3m',0])
