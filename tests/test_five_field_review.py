import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from tests.test_overall_delivery_bridge import OverallDeliveryBridgeTests
from audio_lab.five_field_review import finalize,load_review,KEYS
from conversation_form import automatic_submission_allowed,apply_listening_review
from conversation_comment_writer import generate


class FiveFieldReviewTests(unittest.TestCase):
    def test_two_quality_fields_skip_source_models_and_unasked_votes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=OverallDeliveryBridgeTests().fixture(folder)
            result['task_profile']['required_answers']=['naturalness','overall']
            with patch('audio_lab.source_detector_compare.score') as detector:
                revised=finalize(folder,result,call=OverallDeliveryBridgeTests().service(['A','B']*2))
            detector.assert_not_called()
            self.assertEqual(set(revised['judgments']),{'naturalness','overall'})
            review=load_review(folder,revised)
            self.assertIsNotNone(review)
            answers=revised['five_field_review']['answers']
            screen={'rows':[{'key':k} for k in answers],'dynamic_schema_complete':True,
                    'dynamic_required_keys':list(answers),'rationale_required':True}
            self.assertTrue(automatic_submission_allowed(revised,answers,screen,allow_candidates=True))

    def test_gpu_request_rejects_cpu_source_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=OverallDeliveryBridgeTests().fixture(folder)
            result['task_profile']['required_answers']=list(KEYS)
            result['inference_device']='cuda'
            source={'device':'cpu','inputs':{n:{'sha256':result['audio_sha256'][n]} for n in 'AB'}}
            with self.assertRaisesRegex(RuntimeError,'GPU-only'):
                finalize(folder,result,source_report=source)

    def test_complete_bound_candidates_reach_rationale_and_submission_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=OverallDeliveryBridgeTests().fixture(folder)
            result['task_profile']['required_answers']=list(KEYS)
            result['judgments']={k:{'judgment':'Unknown'} for k in KEYS}
            source={'inputs':{n:{'sha256':result['audio_sha256'][n]} for n in 'AB'}}
            assessed={'candidates':{'A':{'judgment':'human','reason':'source_test'},'B':{'judgment':'AI','reason':'source_test'}}}
            with patch('audio_lab.source_policy.apply_profile',return_value=assessed), \
                 patch('audio_lab.conversation_judge.audio_input',return_value=None), \
                 patch('audio_lab.source_activity.speech_evidence',return_value={'speech_fraction':1,'regions':[]}), \
                 patch('audio_lab.source_activity.guard_candidate',side_effect=lambda c,e:c):
                revised=finalize(folder,result,source_report=source,
                    call=OverallDeliveryBridgeTests().service(['A','B']*3))
            self.assertEqual(revised['state'],'candidate_ready')
            reviewed=load_review(folder,revised)
            self.assertIsNotNone(reviewed)
            revised,answers=apply_listening_review(revised,dict(revised['five_field_review']['answers']),reviewed)
            self.assertNotIn('user_reviewed_overall',revised)
            self.assertEqual(answers['human_a'],'真人')
            self.assertEqual(answers['human_b'],'AI')
            screen={'rows':[{'key':k} for k in KEYS],'rationale_required':True}
            self.assertTrue(automatic_submission_allowed(revised,answers,screen,allow_candidates=True))
            self.assertFalse(automatic_submission_allowed(revised,answers,screen,allow_candidates=False))
            self.assertEqual(generate(folder,revised,answers),reviewed['text'])
            broken=copy.deepcopy(revised);broken['five_field_review']['reviews']['naturalness']['order_consistent']=False
            self.assertFalse(automatic_submission_allowed(broken,answers,screen,allow_candidates=True))
            (folder/'source_detector_comparison.json').write_text('{}')
            self.assertIsNone(load_review(folder,revised))
