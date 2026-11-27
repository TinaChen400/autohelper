"""CPU changes execution device while preserving role/order decisions."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np


class ReferenceCpuModelTests(unittest.TestCase):
    def test_five_reference_questions_reach_submit_and_next_question_with_original_flow(self):
        from conversation_reference import run_reference
        from types import SimpleNamespace
        image=np.zeros((400,800,3),dtype=np.uint8)
        submitted=[]
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(5):
                folder=Path(tmp)/str(index);folder.mkdir()
                identity=[['prompt',str(15563534+index)],['run','29214']]
                (folder/'identity.json').write_text(json.dumps(identity))
                names=('Reference1','Reference2','A','B')
                for name in names:(folder/(name+'.wav')).write_bytes((name+str(index)).encode())
                result={'judgment':'A','decision_basis':'model_order_consensus','complete_question_identity':True,
                    'question_identity':identity,'sources_unchanged':True,'runtime':{'ready':True,'device':'cpu'},
                    'audio_sha256':{n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in names},
                    'role_checks':[{'speaker':role,'order':order,'judgment':'A'} for role in (1,2) for order in (['A','B'],['B','A'])]}
                flow=SimpleNamespace(folder=folder,identity=identity,allow_candidate_auto_submit=False,
                    reference_consensus_auto_submit=True,submit=False,durations={},
                    status=Mock(),send=Mock(),mark_phase=Mock(),record=Mock(),scroll_page=Mock(),mouse=Mock(),
                    ensure_listening_started=Mock(),
                    detector=Mock(),grab=Mock(return_value=(image,None)),hwnd=1,wait_for_manual_submit=Mock(return_value=True))
                def fill(*args,**kwargs):
                    self.assertTrue(kwargs['submit']);self.assertEqual(args[4],{'speaker':'A'})
                    args[5]();submitted.append(index)
                    return 'submitted virtually'
                with patch('conversation_reference.read_reference_schema',return_value=(('Reference1','Reference2'),[])), \
                     patch('conversation_reference.prepare_multifield_reference',return_value=False), \
                     patch('conversation_resume.same_question_source',return_value=None), \
                     patch('conversation_resume.same_question_recording_sources',return_value=[]), \
                     patch('conversation_reference.preflight_reference_review'), \
                     patch('conversation_reference.pause_dialogues_for_reference'), \
                     patch('conversation_reference.capture_reference'), \
                     patch('conversation_reference.restore_reference_analysis',return_value=result), \
                     patch('conversation_reference.verify_reference_identity'), \
                     patch('conversation_form_prefetch.reuse',return_value=(image,{'rows':[{'key':'speaker'}]})), \
                     patch('conversation_form.fill_and_submit',side_effect=fill):
                    self.assertTrue(run_reference(flow))
                flow.wait_for_manual_submit.assert_called_once_with(after_automatic_submit=True)
                self.assertEqual(json.loads((folder/'submit_attempt.json').read_text())['answers'],{'speaker':'A'})
            self.assertEqual(submitted,[0,1,2,3,4])

    def test_original_role_loop_runs_both_orders_for_both_speakers_on_cpu(self):
        from audio_lab.reference_role_review import main
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            evidence={'conversations':{name:{'windows':[
                {'start':0,'end':2,'closest_reference':1},
                {'start':2,'end':4,'closest_reference':2}]} for name in 'AB'}}
            (folder/'reference_similarity_evidence.json').write_text(json.dumps(evidence))
            engine=Mock();engine.ask.side_effect=['CHOICE: B','CHOICE: C','CHOICE: B','CHOICE: C']
            with patch('audio_lab.reference_role_review.AudioReviewer',return_value=engine) as reviewer, \
                 patch('audio_lab.reference_role_review.audio_input',return_value=np.ones(64000,dtype=np.float32)), \
                 patch('audio_lab.reference_role_review.speech_evidence',return_value={'regions':[{'start':0,'end':4}]}):
                main(folder,'cpu')
            self.assertEqual(reviewer.call_args.kwargs,{'evidence_first':False,'device':'cpu','model_name':'3b'})
            result=json.loads((folder/'reference_role_review.json').read_text())
            self.assertEqual(result['device'],'cpu');self.assertEqual(result['judgment'],'A')
            self.assertEqual([r['speaker'] for r in result['checks']],[1,1,2,2])
            self.assertEqual([r['order'] for r in result['checks']],[['A','B'],['B','A']]*2)
            self.assertEqual(engine.ask.call_count,4)
            for call in engine.ask.call_args_list:self.assertEqual(len(call.args[1]),3)


if __name__=='__main__':unittest.main()
