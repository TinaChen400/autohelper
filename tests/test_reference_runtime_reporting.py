"""Saved incident replay: a model which never ran cannot disagree."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch

from audio_lab.runtime_health import RuntimeUnavailable,require_reference_runtime
from conversation_reference import preflight_reference_review,reference_unresolved_message


class ReferenceRuntimeReportingTests(unittest.TestCase):
    def incident(self):
        return json.loads((Path(__file__).parent/'fixtures/nov16_reference_runtime_failure.json').read_text(encoding='utf-8'))

    def test_actual_saved_failure_reports_unrun_model_instead_of_disagreement(self):
        result=self.incident()
        self.assertEqual(result['role_checks'],[])
        message=reference_unresolved_message(result)
        self.assertIn('未运行',message);self.assertIn('4551',message)
        self.assertNotIn('不一致',message)

    def test_real_disagreement_stays_distinct_from_environment_failure(self):
        self.assertIn('未得到一致',reference_unresolved_message({'runtime_unavailable':False}))

    def test_reference_capability_reports_both_failures_when_no_backend_works(self):
        with patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('WinError 4551')), \
             patch('audio_lab.runtime_health.require_cpu_reference',side_effect=RuntimeUnavailable('CPU identity unavailable')):
            with self.assertRaisesRegex(RuntimeUnavailable,'CPU identity unavailable'):
                require_reference_runtime('.')

    def test_reference_cpu_fallback_uses_the_identity_model_and_keeps_gpu_reason(self):
        with patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('WinError 4551')), \
             patch('audio_lab.runtime_health.require_cpu_reference',return_value={'ready':True,'runtime':'cpu-python','device':'cpu'}):
            result=require_reference_runtime('.')
        self.assertEqual(result['device'],'cpu');self.assertTrue(result['fallback'])
        self.assertIn('4551',result['gpu_error'])

    def test_cpu_review_launch_retains_original_worker_and_bounded_timeout(self):
        from audio_lab.runtime_health import review_reference
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'reference_role_review.json').write_text(json.dumps({'judgment':'A','checks':[{'judgment':'A'}]}))
            with patch('audio_lab.runtime_health.require_reference_runtime',return_value={'ready':True,'runtime':'cpu-python','device':'cpu'}), \
                 patch('audio_lab.runtime_health.subprocess.run',return_value=SimpleNamespace(returncode=0)) as run:
                result=review_reference(folder,'.')
            command=run.call_args.args[0]
            self.assertEqual(command[0],'cpu-python');self.assertEqual(command[-2:],['--device','cpu'])
            self.assertEqual(run.call_args.kwargs['timeout'],3000)
            self.assertEqual(result['runtime']['device'],'cpu')

    def test_reference_auto_mode_requires_complete_real_consensus_and_unchanged_audio(self):
        import hashlib
        from copy import deepcopy
        from conversation_reference import reference_consensus_submission_allowed
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            names=('Reference1','Reference2','A','B')
            for name in names:(folder/(name+'.wav')).write_bytes(name.encode())
            identity=[['prompt','15563534'],['run','29214']]
            (folder/'identity.json').write_text(json.dumps(identity))
            flow=SimpleNamespace(folder=folder,reference_consensus_auto_submit=True,identity=identity)
            result={'judgment':'A','decision_basis':'model_order_consensus',
                    'question_identity':identity,'runtime':{'ready':True,'device':'cpu'},
                    'sources_unchanged':True,'complete_question_identity':True,
                    'audio_sha256':{name:hashlib.sha256(name.encode()).hexdigest() for name in names},
                    'role_checks':[{'speaker':role,'order':order,'judgment':'A'}
                        for role in (1,2) for order in (['A','B'],['B','A'])]}
            self.assertTrue(reference_consensus_submission_allowed(flow,result))
            for key,value in (('decision_basis','similarity_inference'),('runtime_unavailable',True),
                              ('complete_question_identity',False),('role_checks',[]),('question_identity',[])):
                broken=deepcopy(result);broken[key]=value
                self.assertFalse(reference_consensus_submission_allowed(flow,broken))
            broken=deepcopy(result);broken['role_checks'][0]['judgment']='B'
            self.assertFalse(reference_consensus_submission_allowed(flow,broken))
            flow.reference_consensus_auto_submit=False
            self.assertFalse(reference_consensus_submission_allowed(flow,result))
            flow.reference_consensus_auto_submit=True
            (folder/'A.wav').write_bytes(b'changed')
            self.assertFalse(reference_consensus_submission_allowed(flow,result))

    def test_preflight_runs_before_capture_without_changing_policy(self):
        flow=SimpleNamespace(allow_candidate_auto_submit=False)
        with patch('audio_lab.runtime_health.require_reference_runtime',side_effect=RuntimeUnavailable('blocked')) as probe:
            with self.assertRaises(RuntimeUnavailable):preflight_reference_review(flow,[],'.')
            probe.assert_called_once_with('.',backend='wavlm_speaker_verification_v1')
        self.assertFalse(flow.allow_candidate_auto_submit)

    def test_reference_flow_stops_before_playback_when_reviewer_is_blocked(self):
        from conversation_reference import run_reference
        with tempfile.TemporaryDirectory() as tmp:
            flow=Mock();flow.folder=Path(tmp);flow.allow_candidate_auto_submit=False
            flow.identity=(('prompt','15563534'),('run','29214'))
            with patch('conversation_reference.read_reference_schema',return_value=(('Reference1','Reference2'),[])), \
                 patch('conversation_resume.same_question_source',return_value=None), \
                 patch('conversation_resume.same_question_recording_sources',return_value=[]), \
                 patch('conversation_reference.pause_dialogues_for_reference') as pause, \
                 patch('conversation_reference.capture_reference') as capture, \
                 patch('audio_lab.runtime_health.require_reference_runtime',side_effect=RuntimeUnavailable('4551')):
                with self.assertRaises(RuntimeUnavailable):run_reference(flow)
            pause.assert_not_called();capture.assert_not_called();flow.record.assert_not_called()

    def test_reusable_candidate_can_reach_existing_hash_checked_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)
            (source/'reference_result.json').write_text(json.dumps({'judgment':'A'}))
            with patch('audio_lab.runtime_health.require_reference_runtime') as probe:
                preflight_reference_review(SimpleNamespace(allow_candidate_auto_submit=False),[source],'.')
            probe.assert_not_called()

    def test_compact_ui_preserves_the_real_reason(self):
        from compact_ui import show_conversation_result
        from tests.test_conversation_startup_recovery import ConversationStartupRecoveryTests
        app=ConversationStartupRecoveryTests().ui()
        message=reference_unresolved_message(self.incident())
        show_conversation_result(app,{'variant':'reference_persona',
            'judgments':{'speaker':{'judgment':'Unknown'}},'manual_submit_required':True,
            'unresolved_message':message})
        app.status.set.assert_called_with(message)
        self.assertIn('未运行',app.top_result.set.call_args.args[0])


if __name__=='__main__':unittest.main()
