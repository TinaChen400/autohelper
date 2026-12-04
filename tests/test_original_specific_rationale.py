"""Actual original-mode rationale source; no generic template escape hatch."""
import json,tempfile,threading,wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest
import numpy as np
from audio_lab.original_rationale import generate,load,valid_text
from integrated_app import RecordedWorkflow

TEXT='A keeps a calm tone, while B stretches the words out.'
NOTES={'A':'The tone is calm, with short pauses after each phrase.',
       'B':'The tone rises sharply and several words are stretched out.'}

def setup(folder):
    (folder/'session.json').write_text(json.dumps({'question_marker':[['prompt','12345'],['run','67890']]}))
    (folder/'task_context.json').write_text('{}')
    for n in 'AB':
        with wave.open(str(folder/(n+'.wav')),'wb') as out:
            out.setnchannels(1);out.setsampwidth(2);out.setframerate(8000);out.writeframes(b'\x01\x00'*8000)

class SpecificOriginalRationaleTests(unittest.TestCase):
    def test_real_generator_protocol_keeps_specific_detail_and_audio_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);setup(folder)
            reviewer=SimpleNamespace(model=SimpleNamespace(device='cuda'),describe=Mock(side_effect=[NOTES['A'],NOTES['B']]))
            reply={'choice':'A','text':TEXT,'evidence':{'A':0,'B':0}}
            call=Mock(return_value={'message':{'content':json.dumps(reply)}})
            import sys
            probe=SimpleNamespace(Reviewer=Mock(),chunks=lambda path:[(0.,1.,np.zeros(16000,np.float32))])
            with patch.dict(sys.modules,{'audio_lab.gemma_audio_probe':probe}):
                row=generate(folder,'A',reviewer_factory=lambda:reviewer,call=call)
            self.assertEqual(row['text'],TEXT);self.assertFalse(row['changes_model_vote'])
            self.assertEqual(reviewer.describe.call_count,2)
            self.assertIsNotNone(load(folder,'A'));self.assertIsNone(load(folder,'B'))
            (folder/'A.wav').write_bytes(b'changed')
            self.assertIsNone(load(folder,'A'))

    def test_short_specific_comment_is_completed_without_adding_traits(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);setup(folder)
            reviewer=SimpleNamespace(model=SimpleNamespace(device='cuda'),describe=Mock(side_effect=[NOTES['A'],NOTES['B']]))
            reply={'choice':'B','text':'B has a sharp tone and drawn-out words.',
                   'evidence':{'A':0,'B':0}}
            probe=SimpleNamespace(Reviewer=Mock(),chunks=lambda path:[(0.,1.,np.zeros(16000,np.float32))])
            with patch.dict(sys.modules,{'audio_lab.gemma_audio_probe':probe}):
                row=generate(folder,'A',reviewer_factory=lambda:reviewer,call=Mock(return_value={'message':{'content':json.dumps(reply)}}))
            self.assertGreaterEqual(len(row['text']),50)
            self.assertTrue(row['text'].startswith(reply['text']))
            self.assertEqual(row['winner'],'B');self.assertTrue(row['changes_model_vote'])

    def test_invented_evidence_indices_cannot_be_accepted(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);setup(folder)
            reviewer=SimpleNamespace(model=SimpleNamespace(device='cuda'),describe=Mock(side_effect=[NOTES['A'],NOTES['B']]))
            reply={'choice':'A','text':TEXT,'evidence':{'A':99,'B':0}}
            probe=SimpleNamespace(Reviewer=Mock(),chunks=lambda path:[(0.,1.,np.zeros(16000,np.float32))])
            with patch.dict(sys.modules,{'audio_lab.gemma_audio_probe':probe}):
                with self.assertRaisesRegex(ValueError,'No specific'):
                    generate(folder,'A',reviewer_factory=lambda:reviewer,call=Mock(return_value={'message':{'content':json.dumps(reply)}}))
            self.assertIsNone(load(folder))

    def test_history_similarity_alone_does_not_block_supported_result(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);setup(folder)
            reviewer=SimpleNamespace(model=SimpleNamespace(device='cuda'),describe=Mock(side_effect=[NOTES['A'],NOTES['B']]))
            reply={'choice':'A','text':TEXT,'evidence':{'A':0,'B':0}}
            probe=SimpleNamespace(Reviewer=Mock(),chunks=lambda path:[(0.,1.,np.zeros(16000,np.float32))])
            with patch.dict(sys.modules,{'audio_lab.gemma_audio_probe':probe}):
                row=generate(folder,'A',reviewer_factory=lambda:reviewer,call=Mock(return_value={'message':{'content':json.dumps(reply)}}),recent=[TEXT])
            self.assertEqual(row['text'],TEXT)

    def test_generic_naturalness_comment_is_rejected(self):
        for text in ("I'd pick A here. It sounds more natural overall than B.",
                     'A sounds more natural overall, so I would go with A here.'):
            self.assertFalse(valid_text(text,'A'))
        self.assertTrue(valid_text(TEXT,'A'))

    def test_analysis_prepares_rationale_before_result_is_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);setup(folder)
            path=folder/'evaluation_decisions.json'
            path.write_text(json.dumps({'judgments':{'naturalness':{'judgment':'A'}}}))
            original=path.read_bytes()
            (folder/'pipeline_status.json').write_text(json.dumps({'state':'draft_ready'}))
            flow=object.__new__(RecordedWorkflow);flow.audio_folder=folder
            flow.rationale_form_ready=threading.Event();flow.rationale_form_ready.set()
            flow.analysis_done=threading.Event();flow.event=threading.Event()
            flow.rating_prefetch={'screen':{'form_schema':{'required_keys':['overall'],'rationale_required':True,'basis':'overall_preference_with_rationale'}}}
            flow.status=Mock();flow.log=Mock();flow.comparison_record=Mock();flow.mouse=Mock()
            row={'text':TEXT,'winner':'A','audio_sha256':{'A':'a','B':'b'}}
            with patch('audio_lab.original_rationale.load',side_effect=[None,row]),patch('integrated_app.subprocess.Popen'),patch('model_process.wait_for_model',side_effect=lambda *a,**kw:self.assertFalse(flow.analysis_done.is_set())):
                flow.prepare_pending_rationale()
            self.assertEqual(flow.comparison_record.update.call_args.kwargs['prepared_rationale']['text'],TEXT)
            self.assertEqual(path.read_bytes(),original);self.assertEqual(flow.mouse.mock_calls,[])
            status=json.loads((folder/'pipeline_status.json').read_text())
            self.assertEqual(status['state'],'draft_ready')
            self.assertEqual(status['rationale_choice'],'A')

    def test_production_writer_uses_prepared_text_not_score_templates(self):
        from legacy_rationale import prepare_field,complete
        image=np.full((400,900,3),255,np.uint8)
        row={'key':'overall','selected':'Response A','selection_state':'selected'}
        screen={'rows':[row],'submit_boxes':[(400,350,40,20)]}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);setup(folder)
            flow=SimpleNamespace(audio_folder=folder,direct_result_fill=True,detailed_rationale_required=True,
                detector=Mock(),mouse=Mock(),snapshot=Mock(return_value=image))
            flow.detector.ui_lines.return_value=[]
            controller=SimpleNamespace(flow=flow,guard_question=Mock(),record=SimpleNamespace(data={}))
            with patch('legacy_rationale.locate',return_value=(100,200,650,100)),patch('legacy_rationale.field_text',side_effect=['',TEXT]),patch('legacy_rationale.empty_field_press',return_value=(110,270,20,10)),patch('audio_lab.original_rationale.load',return_value={'text':TEXT}),patch('rationale_style.evidence_reason',side_effect=AssertionError('generic fallback forbidden')),patch('rating_reader.refresh_selections',return_value=[row]),patch('rating_reader.submit_enabled',return_value=True):
                prepare_field(flow,image,screen)
                flow.mouse.click_box.side_effect=lambda *a,**kw:kw['before_press']()
                complete(controller,image,screen,{'overall':{'judgment':'A'}})
            flow.mouse.type_ascii.assert_called_once_with(TEXT)

    def test_compact_preview_shows_prepared_reason_before_typing(self):
        from compact_ui import show_legacy_model_summary
        with tempfile.TemporaryDirectory() as tmp:
            app=SimpleNamespace(top_result=Mock(),rationale_preview=Mock())
            show_legacy_model_summary(app,{'prepared_rationale':{'text':TEXT}},tmp)
            self.assertIn(TEXT,app.rationale_preview.set.call_args.args[0])


class SpecificPreferenceRoutingTests(unittest.TestCase):
    def test_audio_comparison_overrides_scalar_for_single_overall_only(self):
        from remote_ratings import judgments_for_form
        votes={'naturalness':{'judgment':'A','evidence':{'A':3.2,'B':3.1}},'overall':{'judgment':'A'},'quality':{'judgment':'Both Good'}}
        original=json.loads(json.dumps(votes))
        schema={'required_keys':['overall'],'basis':'overall_preference_with_rationale'}
        flow=SimpleNamespace(audio_folder=Path('.'),detailed_rationale_required=True)
        row={'winner':'B','text':'B pauses between phrases, while A runs the words together.',
             'audio_sha256':{'A':'a','B':'b'},'supporting_quotes':{'A':'runs','B':'pauses'}}
        with patch('audio_lab.original_rationale.load',return_value=row) as loader:
            result=judgments_for_form(votes,schema,flow=flow)
            self.assertEqual(result['overall']['judgment'],'B')
            self.assertEqual(votes,original)
            loader.reset_mock()
            multi={'required_keys':['naturalness','overall'],'factor_keys':[],'basis':'complete_bordered_form_and_factor_options'}
            result=judgments_for_form(votes,multi,flow=flow)
            loader.assert_not_called()
            self.assertEqual(result['overall']['judgment'],'A')


class ActualSpecificWriterReplayTests(unittest.TestCase):
    def test_observed_placeholder_q_g_error_does_not_look_like_user_text(self):
        from legacy_rationale import is_placeholder
        self.assertTrue(is_placeholder('Reguired.In 1-2 sentences, explain what made you prefer the response.'))
        self.assertFalse(is_placeholder('I prefer B. Its tone fits the words.'))
        self.assertFalse(is_placeholder('Reguired, but I would pick B for its pauses.'))

    def test_actual_saved_inference_is_the_text_sent_to_the_field(self):
        import shutil
        from scripts.replay_nov24_overall_form import main
        fixture=Path(__file__).parent/'fixtures/dec01_specific_rationale/case_A'
        self.assertTrue((fixture/'original_audio_rationale.json').exists(),'Required fresh inference fixture is missing')
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            folder=Path(tmp)
            for name in ('A.wav','B.wav','session.json','task_context.json','original_audio_rationale.json'):
                shutil.copy2(fixture/name,folder/name)
            shutil.copy2(fixture/'evaluation_decisions.json',folder/'model_validation.json')
            prepared=load(folder);self.assertIsNotNone(prepared)
            with patch('rationale_style.evidence_reason',side_effect=AssertionError('No score template fallback')):
                main(folder,fixture/'blank_form.png',flow_options={'detailed_rationale_required':True})
            report=json.loads((folder/'form_replay_report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['rationale'],prepared['text'])
            self.assertEqual(report['winner'],prepared['winner'])
            self.assertTrue(report['rationale_verified']);self.assertFalse(report['desktop_input_sent'])

    def test_every_completed_capture_prefetches_even_without_short_listening(self):
        flow=object.__new__(RecordedWorkflow);flow.audio_folder=Path('.')
        flow.analysis_done=threading.Event();flow.log=Mock();flow.prefetch_rating_form=Mock()
        flow.round_captured=False;flow.settings=SimpleNamespace(short_enabled=False)
        with patch('integrated_app.threading.Thread') as thread:
            flow.on_first_round_complete()
            thread.return_value.start.assert_called_once()
        flow.prefetch_rating_form.assert_called_once()
        flow.on_first_round_complete();flow.prefetch_rating_form.assert_called_once()

    def test_missing_specific_result_cannot_silently_fall_back_to_naturalness(self):
        from legacy_rationale import prepare_field,complete
        image=np.full((400,900,3),255,np.uint8)
        row={'key':'overall','selected':'Response A','selection_state':'selected'}
        screen={'rows':[row],'submit_boxes':[(400,350,40,20)]}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);setup(folder)
            flow=SimpleNamespace(audio_folder=folder,direct_result_fill=True,detailed_rationale_required=True,
                detector=Mock(),mouse=Mock(),snapshot=Mock(return_value=image))
            flow.detector.ui_lines.return_value=[]
            controller=SimpleNamespace(flow=flow,guard_question=Mock(),record=SimpleNamespace(data={}))
            with patch('legacy_rationale.locate',return_value=(100,200,650,100)),patch('legacy_rationale.field_text',return_value=''),patch('audio_lab.original_rationale.load',return_value=None),patch('rationale_style.evidence_reason') as old:
                prepare_field(flow,image,screen)
                with self.assertRaisesRegex(RuntimeError,'具体听感理由'):
                    complete(controller,image,screen,{'overall':{'judgment':'A'}})
            old.assert_not_called();flow.mouse.type_ascii.assert_not_called()
