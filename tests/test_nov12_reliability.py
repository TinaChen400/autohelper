import hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from conversation_auto import start_conversation
from conversation_reference import restore_reference_analysis
from rating_reader import question_marker
from audio_lab.runtime_health import review_reference,RuntimeUnavailable
from tests.test_conversation_continuous_mode import ContinuousModeTests

ROOT=Path(__file__).resolve().parents[1]


class ReliabilityTests(unittest.TestCase):
    def test_saved_failed_badges_recovered_without_changing_digits(self):
        count=0
        for p in (ROOT/'artifacts/conversation_auto').glob('20261112_*'):
            if not (p/'failure.json').exists():continue
            failure=json.loads((p/'failure.json').read_text(encoding='utf-8'))
            if 'Prompt/Run' not in failure.get('error',''):continue
            obs=json.loads((p/'last_observation.json').read_text(encoding='utf-8'))
            marker=question_marker([(r['box'],r['text'],r['score']) for r in obs['lines']])
            self.assertEqual(set(dict(marker)),{'prompt','run'},p.name)
            for key,value in marker:self.assertTrue(any(value in r['text'] for r in obs['lines']))
            count+=1
        self.assertEqual(count,38)

    def test_badge_aliases_do_not_parse_prose_or_correct_identifier_digits(self):
        self.assertEqual(question_marker([(None,'Someone said Prorpt #15563185Rum#29214 in a sentence',.99)]),())
        self.assertEqual(dict(question_marker([(None,'Prorpt #1556318Rum#29214',.99)]))['prompt'],'1556318')

    def test_three_same_errors_stop_instead_of_creating_87_attempts(self):
        helper=ContinuousModeTests()
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            event=Mock();event.is_set.return_value=False;event.wait.return_value=False
            app=helper.app(event,Mock());flows=[helper.flow() for _ in range(3)]
            for f in flows:f.folder=Path(tmp);f.run.side_effect=RuntimeError('same bad metadata')
            with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',side_effect=flows) as factory:
                with self.assertRaisesRegex(RuntimeError,'达到上限'):start_conversation(app)
            self.assertEqual(factory.call_count,3)
            journal=json.loads((Path(tmp)/'continuous_recovery.json').read_text(encoding='utf-8'))
            self.assertEqual(journal['same_error_attempts'],3)

    def test_permanent_dll_failure_does_not_retry(self):
        helper=ContinuousModeTests()
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            event=Mock();event.is_set.return_value=False;app=helper.app(event,Mock());f=helper.flow();f.folder=Path(tmp)
            f.run.side_effect=RuntimeUnavailable('WinError 4551 blocked torch')
            with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',return_value=f) as factory:
                with self.assertRaisesRegex(RuntimeError,'不能靠重试恢复'):start_conversation(app)
            factory.assert_called_once();event.wait.assert_not_called()

    def test_role_review_uses_gpu_executable_instead_of_cpu_import(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            folder=Path(tmp);(folder/'reference_role_review.json').write_text(json.dumps({'judgment':'B','checks':[]}))
            with patch('audio_lab.runtime_health.probe_cuda',return_value={'ready':True,'runtime':'gpu-python'}), \
                    patch('audio_lab.runtime_health.subprocess.run',return_value=SimpleNamespace(returncode=0)) as run:
                self.assertEqual(review_reference(folder,ROOT)['judgment'],'B')
            self.assertEqual(run.call_args.args[0][0],'gpu-python')
            self.assertIn('reference_role_review.py',run.call_args.args[0][1])

    def test_analysis_restore_requires_same_identity_and_complete_audio_hashes(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            base=Path(tmp);old=base/'old';new=base/'new';old.mkdir();new.mkdir()
            identity=[['prompt','15563185'],['run','29214']];hashes={}
            for name in ('Reference1','Reference2','A','B'):
                (new/(name+'.wav')).write_bytes(name.encode());hashes[name]=hashlib.sha256(name.encode()).hexdigest()
            (old/'identity.json').write_text(json.dumps(identity))
            (old/'reference_result.json').write_text(json.dumps({'pipeline_version':2,'audio_sha256':hashes,
                'judgment':'B','sources_unchanged':True,'decision_basis':'similarity_inference'}))
            self.assertEqual(restore_reference_analysis(new,[old],identity,True)['judgment'],'B')
            self.assertIsNone(restore_reference_analysis(new,[old],identity,False))
            (new/'A.wav').write_bytes(b'other audio')
            self.assertIsNone(restore_reference_analysis(new,[old],identity,True))
