import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch,Mock
from audio_lab.reference_decision import reference_names,similarity_inference
from audio_lab import runtime_health  # Import before temporary sys.modules overlays.


class ReferenceDecisionTests(unittest.TestCase):
    def fast_pipeline(self,evidence,authorized=True,mutate=False,identity=None):
        from audio_lab.reference_pipeline import run
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root);names=['Reference1','Reference2']
            for name in (*names,'A','B'):(folder/(name+'.wav')).write_bytes(name.encode())
            (folder/'task_variant.json').write_text(json.dumps({'reference_required':names,
                'allow_similarity_inference':authorized,'reference_review_policy':'similarity_first'}))
            (folder/'identity.json').write_text(json.dumps(identity or [['prompt','15098141'],['run','27937']]))
            def analyze(target):
                (target/'reference_similarity_evidence.json').write_text(json.dumps(evidence))
                if mutate:(target/'A.wav').write_bytes(b'changed')
            def review(target):
                (target/'reference_role_review.json').write_text(json.dumps({'judgment':'Unknown','checks':[]}))
            model=Mock(side_effect=review)
            def separated_review(target,root):
                model(target)
                return json.loads((target/'reference_role_review.json').read_text())
            with patch.dict('sys.modules',{'audio_lab.reference_voice_evidence':SimpleNamespace(analyze=analyze)}), \
                    patch('audio_lab.runtime_health.review_reference',side_effect=separated_review):
                result=run(folder)
            return result,model.call_count

    def test_same_direction_roles_publish_tentative_answer_without_four_model_calls(self):
        result,calls=self.fast_pipeline(self.evidence([.6,.7],[.5,.6]))
        self.assertEqual(result['judgment'],'A');self.assertEqual(calls,0)
        self.assertTrue(result['model_review_skipped']);self.assertEqual(result['model_judgment'],'NotRun')
        self.assertEqual(result['confidence'],'tentative')

    def test_role_disagreement_keeps_model_review(self):
        result,calls=self.fast_pipeline(self.evidence([.7,.4],[.5,.6]))
        self.assertEqual(calls,1);self.assertFalse(result['model_review_skipped'])

    def test_fast_answer_never_bypasses_consent_identity_or_audio_hash(self):
        for kwargs in ({'authorized':False},{'mutate':True},{'identity':[['prompt','15'],['run','27937']]}):
            with self.subTest(kwargs=kwargs):
                result,_=self.fast_pipeline(self.evidence([.6,.7],[.5,.6]),**kwargs)
                self.assertEqual(result['judgment'],'Unknown')
                self.assertFalse(result['model_review_skipped'])

    def test_pipeline_inference_requires_authorization_identity_and_unchanged_audio(self):
        from audio_lab.reference_pipeline import run
        for authorized,mutate,identity,expected in ((True,False,[['prompt','15098389'],['run','27937']],'A'),
                (False,False,[['prompt','15098389'],['run','27937']],'Unknown'),
                (True,True,[['prompt','15098389'],['run','27937']],'Unknown'),
                (True,False,[['prompt','15'],['run','27937']],'Unknown')):
            with self.subTest(authorized=authorized,mutate=mutate,identity=identity),tempfile.TemporaryDirectory() as root:
                folder=Path(root)
                for name in ('Reference1','A','B'):(folder/(name+'.wav')).write_bytes(name.encode())
                (folder/'task_variant.json').write_text(json.dumps({'reference_required':['Reference1'],
                    'allow_similarity_inference':authorized}))
                (folder/'identity.json').write_text(json.dumps(identity))
                def analyze(target):
                    (target/'reference_similarity_evidence.json').write_text(json.dumps(self.evidence([.7],[.5])))
                def review(target):
                    if mutate:(target/'A.wav').write_bytes(b'changed')
                    (target/'reference_role_review.json').write_text(json.dumps({'judgment':'Unknown','checks':[]}))
                def separated_review(target,root):
                    review(target)
                    return json.loads((target/'reference_role_review.json').read_text())
                with patch.dict('sys.modules',{'audio_lab.reference_voice_evidence':SimpleNamespace(analyze=analyze)}), \
                        patch('audio_lab.runtime_health.review_reference',side_effect=separated_review):
                    result=run(folder)
                self.assertEqual(result['judgment'],expected)
                self.assertNotIn('Reference2',result['audio_sha256'])
                if expected=='A':self.assertEqual(result['decision_basis'],'similarity_inference')

    def evidence(self,a,b):
        return {'conversations':{side:{'summary':{'speaker_'+str(i+1):{'windows':4,'median':v}
            for i,v in enumerate(values)}} for side,values in (('A',a),('B',b))}}

    def test_single_reference_does_not_require_second_recording(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)
            self.assertEqual(reference_names(folder),('Reference1','Reference2'))
            (folder/'task_variant.json').write_text(json.dumps({'reference_required':['Reference1']}))
            self.assertEqual(reference_names(folder),('Reference1',))

    def test_two_speakers_both_favor_a_even_when_model_has_no_consensus(self):
        result=similarity_inference(self.evidence([.737,.444],[.648,.307]),('Reference1','Reference2'))
        self.assertEqual(result['judgment'],'A');self.assertEqual(result['confidence'],'tentative')

    def test_single_speaker_b_and_no_invented_second_role(self):
        result=similarity_inference(self.evidence([.4],[.6]),('Reference1',))
        self.assertEqual(result['judgment'],'B');self.assertEqual(len(result['roles']),1)

    def test_missing_weak_or_nonfinite_evidence_does_not_invent_answer(self):
        for value in (None,float('nan')):
            self.assertEqual(similarity_inference(self.evidence([value],[.6]),('Reference1',))['judgment'],'Unknown')
        e=self.evidence([.4],[.6]);e['conversations']['A']['summary']['speaker_1']['windows']=1
        self.assertEqual(similarity_inference(e,('Reference1',))['judgment'],'Unknown')
        self.assertEqual(similarity_inference(self.evidence([.4],[.4]),('Reference1',))['judgment'],'Unknown')


if __name__=='__main__':unittest.main()
