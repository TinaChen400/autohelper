"""Identity safeguards beyond playback protocol mocks."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
import numpy as np


class SpeakerIdentityTests(unittest.TestCase):
    def test_resume_skips_bad_hash_copies_but_preserves_other_reference(self):
        from conversation_resume import restore_latest_recording
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);identity=[['prompt','123456'],['run','12345']]
            sources=[root/n for n in ('latest','original','fresh')];destination=root/'next';destination.mkdir()
            for i,folder in enumerate(sources):
                folder.mkdir();(folder/'identity.json').write_text(json.dumps(identity))
                (folder/'Reference1.wav').write_bytes(b'bad' if i<2 else b'clean')
                (folder/'Reference2.wav').write_bytes(b'good')
            result={'identity_backend':'wavlm_speaker_verification_v1','question_identity':identity,
                'audio_sha256':{'Reference1':hashlib.sha256(b'bad').hexdigest()},
                'reference_input_issues':[{'reference':'Reference1','status':'inconsistent_reference'}]}
            (sources[0]/'reference_result.json').write_text(json.dumps(result))
            with patch('conversation_resume.restore_recording',return_value=True) as restore:
                found=restore_latest_recording(root,destination,identity,'Reference1',10,candidates=sources)
                self.assertEqual(found,sources[2]);self.assertEqual(restore.call_count,1)
            with patch('conversation_resume.restore_recording',return_value=True) as restore:
                self.assertEqual(restore_latest_recording(root,destination,identity,'Reference2',10,candidates=sources),sources[0])
            # A different question must not quarantine a same-byte recording.
            result['question_identity']=[['prompt','654321'],['run','12345']]
            (sources[0]/'reference_result.json').write_text(json.dumps(result))
            with patch('conversation_resume.restore_recording',return_value=True):
                self.assertEqual(restore_latest_recording(root,destination,identity,'Reference1',10,candidates=sources),sources[0])

    def test_short_speech_between_silences_is_retained_without_padding(self):
        from audio_lab.speaker_verification import speech_samples,voiced_windows
        audio=np.arange(64000,dtype=np.float32)
        evidence={'regions':[{'start':1.5,'end':2.75}]}
        with patch('audio_lab.source_activity.speech_evidence',return_value=evidence):
            np.testing.assert_array_equal(speech_samples(audio),audio[24000:44000])
            rows=voiced_windows(audio)
            self.assertEqual((rows[0][0],rows[0][1]),(1.5,2.75))
            np.testing.assert_array_equal(rows[0][2],audio[24000:44000])

    def test_nonspeech_and_nonfinite_embeddings_cannot_produce_a_vote(self):
        from audio_lab.speaker_verification import speech_samples,compare_vectors
        with patch('audio_lab.source_activity.speech_evidence',return_value={'regions':[]}):
            with self.assertRaises(ValueError):speech_samples(np.zeros(64000))
        with self.assertRaises(ValueError):compare_vectors(np.ones((1,2)),{'A':np.array([[np.nan,1]])})

    def test_input_failure_is_distinct_from_runtime_failure(self):
        from audio_lab.speaker_identity_review import evaluate
        from conversation_reference import reference_unresolved_message
        with tempfile.TemporaryDirectory() as tmp:
            encoder=SimpleNamespace(device='cpu',weight_hash='sha')
            with patch('audio_lab.speaker_identity_review.score_recordings',side_effect=ValueError('insufficient speech')):
                result=evaluate(Path(tmp),encoder)
            self.assertFalse(result['runtime_unavailable'])
            self.assertEqual(result['judgment'],'Unknown')
            self.assertIn('insufficient speech',reference_unresolved_message(result))

    def test_specialist_pipeline_does_not_run_legacy_evidence_or_infer_over_bad_input(self):
        from audio_lab.reference_pipeline import run
        from audio_lab.speaker_verification import BACKEND
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);identity=[['prompt','123456'],['run','12345']]
            (folder/'identity.json').write_text(json.dumps(identity))
            (folder/'task_variant.json').write_text(json.dumps({'identity_backend':BACKEND}))
            review={'judgment':'A','checks':[],'reference_input_checks':[{'reference':'Reference1','status':'inconsistent_reference'}]}
            with patch('audio_lab.runtime_health.review_reference',return_value=review) as worker, \
                 patch('audio_lab.reference_voice_evidence.analyze') as legacy:
                result=run(folder)
            legacy.assert_not_called();self.assertEqual(result['judgment'],'Unknown')
            self.assertEqual(worker.call_args.kwargs,{'backend':BACKEND})
            self.assertEqual(result['model_judgment'],'A')

    def test_submission_recomputes_aggregate_and_binds_exact_audio(self):
        from conversation_reference import reference_consensus_submission_allowed
        from audio_lab.speaker_verification import BACKEND
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);identity=[['prompt','123456'],['run','12345']]
            (folder/'identity.json').write_text(json.dumps(identity))
            (folder/'task_variant.json').write_text(json.dumps({'reference_required':['Reference1','Reference2']}))
            names=['Reference1','Reference2','A','B']
            for n in names:(folder/(n+'.wav')).write_bytes(n.encode())
            orders=[['A','B'],['B','A']]
            # Roles disagree, but the fixed equal-role aggregate prefers A.
            checks=[{'speaker':i+1,'order':o,'scores':s} for o in orders
                for i,s in enumerate(({'A':.9,'B':.5},{'A':.6,'B':.7}))]
            result={'identity_backend':BACKEND,'pipeline_version':3,'decision_basis':'speaker_embedding_order_consensus',
                'judgment':'A','order_stable':True,'sources_unchanged':True,'complete_question_identity':True,
                'runtime':{'ready':True},'implementation_sha256':'impl','model_sha256':'model','question_identity':identity,
                'role_checks':checks,'order_checks':[{'order':o,'aggregate_scores':{'A':.75,'B':.6},'judgment':'A'} for o in orders],
                'audio_sha256':{n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in names}}
            flow=SimpleNamespace(folder=folder,identity=identity,reference_consensus_auto_submit=True)
            with patch('audio_lab.speaker_identity_review.qualification',return_value={'qualified':True}), \
                 patch('audio_lab.speaker_identity_review.implementation_digest',return_value='impl'):
                self.assertTrue(reference_consensus_submission_allowed(flow,result))
                result['order_checks'][0]['aggregate_scores']['B']=.2
                self.assertFalse(reference_consensus_submission_allowed(flow,result))
                result['order_checks'][0]['aggregate_scores']['B']=.6
                (folder/'B.wav').write_bytes(b'changed')
                self.assertFalse(reference_consensus_submission_allowed(flow,result))


if __name__=='__main__':unittest.main()
