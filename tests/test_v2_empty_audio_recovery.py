import json,hashlib,tempfile,unittest,wave,shutil
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from v2_audio_output import generate,AudioObservationUnavailable,validate_empty_retry
from v2_joint_audio_notes import parse
from v2_legacy_capture import measured_coverage

class EmptyOutputTests(unittest.TestCase):
    valid=json.dumps({'A':'A leaves space after each question.','B':'B runs straight into the next reply.',
                      'contrast':'A separates the replies more clearly.'})
    def reviewer(self,texts):
        return SimpleNamespace(torch=SimpleNamespace(inference_mode=nullcontext),
            model=SimpleNamespace(generate=Mock(return_value=[[1,2,3,4]])),
            processor=SimpleNamespace(decode=Mock(side_effect=texts)))

    def test_normal_result_keeps_single_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.reviewer([self.valid]);row,count=generate(r,{},1,Path(tmp),parse)
            self.assertEqual(count,1);r.model.generate.assert_called_once_with(max_new_tokens=320,do_sample=False)

    def test_empty_output_retries_once_same_inputs_and_preserves_both_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            actual=json.loads(Path('tests/fixtures/dec06_v2_empty_audio_receipt/joint_audio_raw.json').read_text())['text']
            folder=Path(tmp);r=self.reviewer([actual,self.valid]);row,count=generate(r,{'audio':'same'},1,folder,parse)
            self.assertEqual(count,2);self.assertEqual(r.model.generate.call_count,2)
            self.assertEqual(r.model.generate.call_args.kwargs['audio'],'same')
            self.assertEqual(r.model.generate.call_args.kwargs['min_new_tokens'],24)
            self.assertEqual(json.loads((folder/'joint_audio_raw_attempt_1.json').read_text())['text'],'')
            self.assertEqual(set(row),{'A','B','contrast'})

    def test_two_empty_outputs_stop_without_fabricated_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.reviewer(['','  '])
            with self.assertRaisesRegex(AudioObservationUnavailable,'连续两次'):generate(r,{},1,Path(tmp),parse)
            self.assertEqual(r.model.generate.call_count,2)

    def test_nonempty_invalid_protocol_stops_clearly_without_extra_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.reviewer(['not audio evidence'])
            with self.assertRaisesRegex(AudioObservationUnavailable,'字段'):generate(r,{},1,Path(tmp),parse)
            self.assertEqual(r.model.generate.call_count,1)

    def test_actual_retry_with_capitalized_contrast_is_valid_without_changing_words(self):
        raw=json.loads(Path('tests/fixtures/dec06_v2_empty_audio_receipt/retry_contrast_case.json').read_text())['text']
        row=parse(raw);self.assertIn('self-doubt',row['contrast'])
        self.assertEqual(parse(raw.replace('Contrast:','CONTRAST:')),row)
        with self.assertRaises(ValueError):parse(raw+'\ncontrast: duplicate complete field')
        with self.assertRaises(ValueError):parse('["A","B","contrast"]')

    def test_only_empty_first_attempt_can_qualify_two_generation_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);r=self.reviewer(['',self.valid]);row,count=generate(r,{},1,folder,parse)
            joint={'observations':row,'generation_attempts_sha256':{str(i):hashlib.sha256((folder/f'joint_audio_raw_attempt_{i}.json').read_bytes()).hexdigest() for i in (1,2)}}
            validate_empty_retry(folder,joint)
            first=folder/'joint_audio_raw_attempt_1.json';data=json.loads(first.read_text());data['text']='an earlier competing opinion'
            first.write_text(json.dumps(data));joint['generation_attempts_sha256']['1']=hashlib.sha256(first.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'第一次为空'):validate_empty_retry(folder,joint)

    def test_ready_resume_preserves_auditable_empty_retry_files(self):
        from v2_ready_resume import restore
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';target=Path(tmp)/'target';source.mkdir();target.mkdir()
            identity=(('prompt','12345'),('run','54321'));hashes={}
            for name in 'AB':
                (source/(name+'.wav')).write_bytes(name.encode());hashes[name]=hashlib.sha256(name.encode()).hexdigest()
            (source/'identity.json').write_text(json.dumps(identity))
            (source/'conversation_review.json').write_text(json.dumps({'inference_device':'cuda','audio_sha256':hashes}))
            row,count=generate(self.reviewer(['',self.valid]),{},1,source,parse)
            joint={'observations':row,'generation_attempts_sha256':{str(i):hashlib.sha256((source/f'joint_audio_raw_attempt_{i}.json').read_bytes()).hexdigest() for i in (1,2)}}
            def audio(src,dest,ident,name,total):shutil.copy2(src/(name+'.wav'),dest/(name+'.wav'));return True
            with patch('v2_ready_resume.restore_audio',side_effect=audio),\
                 patch('audio_lab.overall_delivery_review.load_review',return_value={'audio_sha256':hashes}),\
                 patch('audio_lab.overall_delivery_review.needs_completion',return_value=False):
                restore(source,target,identity,{'A':1,'B':1})
            validate_empty_retry(target,joint)

    def test_failure_is_shown_as_actual_audio_cause_and_stops_automatic_recovery(self):
        from conversation_v2 import ConversationV2
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'v2_audio_child_error.json').write_text(json.dumps({'type':'AudioObservationUnavailable','error':'连续两次空结果'}))
            flow=ConversationV2.__new__(ConversationV2);flow.folder=folder
            with patch('v2_parallel.prestart'),patch('conversation_auto.ConversationAuto.analyze_and_fill',side_effect=RuntimeError('模型进程异常退出：1')):
                with self.assertRaisesRegex(RuntimeError,'v2 无有效音频模型输出.*空结果'):
                    ConversationV2.analyze_and_fill(flow)

class LegacyReceiptTests(unittest.TestCase):
    identity={'prompt':'16453547','run':'35387'}
    def setup_evidence(self,root):
        source=root/'raw';target=root/'restored';source.mkdir();target.mkdir()
        proof={'expected_seconds':1,'complete_playback_observed':True,
               'readings':[{'current':0,'total':1,'monotonic':0},{'current':1,'total':1,'monotonic':1}]}
        for folder in (source,target):
            (folder/'identity.json').write_text(json.dumps(self.identity))
            (folder/'A_playback.json').write_text(json.dumps(proof))
            with wave.open(str(folder/'A.wav'),'wb') as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(8000);w.writeframes(b'\x10\x00'*8000)
        raw=source/'capture_A';raw.mkdir();shutil.copy2(source/'A.wav',raw/'whole.wav')
        (raw/'capture_status.json').write_text(json.dumps({'state':'saved','pcm_peak':16}))
        digest=hashlib.sha256((target/'A.wav').read_bytes()).hexdigest()
        (target/'restored_evidence.json').write_text(json.dumps({'source':str(source),'same_question_verified':True,'audio_sha256':{'A':digest}}))
        return source,target

    def test_general_receipt_revalidates_real_raw_audio_and_creates_individual_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target=self.setup_evidence(Path(tmp))
            with patch('v2_policy.enabled',return_value=True):result=measured_coverage(target,'A',self.identity)
            self.assertEqual(result['ratio'],1)
            self.assertTrue((target/'A_restored.json').exists())
            with patch('v2_policy.enabled',return_value=True):self.assertEqual(measured_coverage(target,'A',self.identity),result)

    def test_changed_audio_cannot_be_replaced_by_unchecked_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target=self.setup_evidence(Path(tmp));(target/'A.wav').write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError,'不一致'):measured_coverage(target,'A',self.identity)
            self.assertFalse((target/'A_restored.json').exists())

    def test_changed_question_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target=self.setup_evidence(Path(tmp));(source/'identity.json').write_text(json.dumps({**self.identity,'run':'99999'}))
            with self.assertRaises(RuntimeError):measured_coverage(target,'A',self.identity)

    def test_missing_raw_capture_or_receipt_stops_with_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target=self.setup_evidence(Path(tmp));(source/'capture_A/whole.wav').unlink()
            with patch('v2_policy.enabled',return_value=True):
                with self.assertRaisesRegex(RuntimeError,'未通过核验'):measured_coverage(target,'A',self.identity)
            (target/'restored_evidence.json').unlink()
            with self.assertRaisesRegex(RuntimeError,'恢复记录缺失'):measured_coverage(target,'A',self.identity)

class RecoveryPriorityTests(unittest.TestCase):
    def test_explicit_latest_capture_is_not_replaced_by_completed_historical_result(self):
        import numpy as np
        from conversation_auto import ConversationAuto
        saved=json.loads(Path('tests/fixtures/nov27_start_gate_false_reject/second_observation.json').read_text())
        view=(np.zeros((1200,1600,3),dtype=np.uint8),
              [(np.array(r['box']),r['text'],r['score']) for r in saved['lines']],saved['players'])
        with tempfile.TemporaryDirectory() as tmp:
            flow=ConversationAuto.__new__(ConversationAuto);flow.folder=Path(tmp)
            flow.identity=();flow.fast_reference_start=True;flow.v2_enabled=True
            flow.capture_resume_source=Path(tmp)/'latest_capture';flow.detector=Mock();flow.detector.read_question_marker=None
            flow.mark_phase=Mock();flow.status=Mock();flow.bind_identity_pixels=Mock()
            flow.pin_saved_identity_pixels=lambda image,identity:identity
            flow.complete_resume_page_playback=Mock();flow.ensure_listening_started=Mock()
            flow.find=lambda n:(None,{'timer':(85,85),'control':'play '+n.lower()})
            flow.mouse=SimpleNamespace(interference_count=0);flow.durations={};flow.replay_driver=None
            flow.record=Mock();flow.stop_capture=Mock();flow.save_capture_recovery_plan=Mock()
            flow.analyze_and_fill=Mock()
            def restore(source,target,identity,name,total):
                self.assertEqual(source,flow.capture_resume_source)
                (target/(name+'_playback.json')).write_text(json.dumps({'complete_playback_observed':True}))
                return True
            with patch('conversation_fast_start.reference_start_view',return_value=view),\
                 patch('audio_lab.runtime_health.require_cuda'),\
                 patch('conversation_resume.restore_recording',side_effect=restore) as restore_audio,\
                 patch('conversation_resume.same_question_recording_sources') as archive:
                flow.run()
            archive.assert_not_called();self.assertEqual(restore_audio.call_count,2)
            flow.record.assert_not_called();flow.analyze_and_fill.assert_called_once_with(resume=None)
