import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from audio_lab.local_conversation_review import review

class ReviewVariantRoutingTests(unittest.TestCase):
    def test_schema_discovered_during_audio_analysis_is_used(self):
        from audio_lab.conversation_pipeline import run_for_question
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);self.prepare(p,'Conversational naturalness')
            identity=[['prompt','123'],['run','456']]
            (p/'identity.json').write_text(json.dumps(identity))
            def finish_analysis(*args,**kwargs):
                observed=json.loads((p/'rationale_transcript_observation.json').read_text())
                observed.update(identity=identity,schema_guard_complete=True,
                    required_keys=['responsiveness','naturalness','overall','human_a','human_b'])
                (p/'question_instructions.json').write_text(json.dumps(observed))
                return {'judgments':{},'validated_for_live_auto_submit':False}
            with patch('audio_lab.conversation_pipeline.run',side_effect=finish_analysis),\
                 patch('audio_lab.direct_delivery_notes.run',return_value={'audio_notes':{'A':[],'B':[]}}) as notes:
                result=run_for_question(p)
            notes.assert_called_once_with(p,supplementary=True)
            self.assertTrue(result['direct_audio_listening'])
            self.assertFalse(result['validated_for_live_auto_submit'])

    def test_verified_five_field_form_runs_complete_audio_evidence_workflow(self):
        from audio_lab.conversation_pipeline import run_for_question
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);self.prepare(p,'Conversational naturalness')
            identity=[['prompt','123'],['run','456']]
            (p/'identity.json').write_text(json.dumps(identity))
            observed=json.loads((p/'rationale_transcript_observation.json').read_text())
            observed.update(identity=identity,schema_guard_complete=True,
                            required_keys=['responsiveness','naturalness','overall','human_a','human_b'])
            (p/'question_instructions.json').write_text(json.dumps(observed))
            original={'judgments':{'overall':{'judgment':'Unknown'},'human_a':{'judgment':'AI'}},
                      'validated_for_live_auto_submit':False}
            with patch('audio_lab.conversation_pipeline.run',return_value=original),\
                 patch('audio_lab.direct_delivery_notes.run',return_value={'route':'complete_five_field'}) as notes:
                result=run_for_question(p)
            notes.assert_called_once_with(p)
            self.assertEqual(result,{'route':'complete_five_field'})

    def test_verified_form_instructions_fix_labels_hidden_below_transcripts(self):
        from audio_lab.conversation_pipeline import run_for_question
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);self.prepare(p)
            full=json.loads((p/'rationale_transcript_observation.json').read_text())
            identity=[['prompt','16841876'],['run','31289']]
            (p/'identity.json').write_text(json.dumps(identity))
            (p/'rationale_transcript_observation.json').write_text(json.dumps({'lines':[
                {'text':'Tts Multiturn Conversation Elo Conversation A Conversation B','score':.99}]}))
            full.update(identity=identity,schema_guard_complete=True,required_keys=['overall'])
            (p/'question_instructions.json').write_text(json.dumps(full))
            with patch('audio_lab.direct_delivery_notes.run',return_value={'route':'notes'}),\
                 patch('audio_lab.conversation_pipeline.run',return_value={'route':'legacy'}):
                self.assertEqual(run_for_question(p),{'route':'notes'})
                full['identity']=[['prompt','99999999'],['run','31289']]
                (p/'question_instructions.json').write_text(json.dumps(full))
                self.assertEqual(run_for_question(p),{'route':'legacy'})

    def test_normal_entry_uses_audio_notes_for_recognized_compact_question(self):
        from audio_lab.conversation_pipeline import run_for_question
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);self.prepare(p)
            with patch('audio_lab.direct_delivery_notes.run',return_value={'route':'audio_notes'}) as notes,\
                 patch('audio_lab.conversation_pipeline.run') as legacy:
                self.assertEqual(run_for_question(p),{'route':'audio_notes'})
            notes.assert_called_once_with(p);legacy.assert_not_called()

    def test_normal_entry_preserves_other_types_in_the_same_mode(self):
        from audio_lab.conversation_pipeline import run_for_question
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);self.prepare(p,'Conversational responsiveness Human likeness')
            with patch('audio_lab.direct_delivery_notes.run') as notes,\
                 patch('audio_lab.conversation_pipeline.run',return_value={'route':'legacy'}) as legacy:
                self.assertEqual(run_for_question(p,best_effort=True),{'route':'legacy'})
            notes.assert_not_called();legacy.assert_called_once_with(p,best_effort=True)

    def prepare(self,path,extra=''):
        for name in 'AB':(path/(name+'.wav')).write_bytes(name.encode())
        evidence={'state':'complete','utmos':{'A':{},'B':{}},'audio_sha256':{
            name:hashlib.sha256(name.encode()).hexdigest() for name in 'AB'}}
        (path/'acoustic_evidence.json').write_text(json.dumps(evidence))
        (path/'rationale_transcript_observation.json').write_text(json.dumps({'lines':[{
            'score':.99,'text':'Tts Multiturn Conversation Elo Conversation A Conversation B Compare the two conversations Rationale for Overall Preference Judge how it is spoken NOT which voices you like or the audio quality '+extra}]}))

    def test_review_only_retains_delivery_rubric_instead_of_audio_quality(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            folder=Path(tmp);self.prepare(folder)
            with patch('audio_lab.local_conversation_review.audio_input',return_value=np.zeros(32000)),\
                 patch('audio_lab.local_conversation_review.initial_replays',return_value=[]),\
                 patch('audio_lab.paired_delivery_review.evaluate',return_value={'route':'delivery'}) as delivery,\
                 patch('audio_lab.local_conversation_review.compare') as legacy:
                self.assertEqual(review(folder,best_effort=False),{'route':'delivery'})
                delivery.assert_called_once();legacy.assert_not_called()

    def test_other_question_type_in_same_mode_keeps_legacy_path(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            folder=Path(tmp);self.prepare(folder,'Conversational responsiveness Human likeness')
            with patch('audio_lab.local_conversation_review.audio_input',return_value=np.zeros(32000)),\
                 patch('audio_lab.local_conversation_review.initial_replays',return_value=[]),\
                 patch('audio_lab.paired_delivery_review.evaluate') as delivery,\
                 patch('audio_lab.label_free_conversation_review.evaluate',return_value={'route':'legacy'}) as legacy:
                self.assertEqual(review(folder,best_effort=True),{'route':'legacy'})
                legacy.assert_called_once();delivery.assert_not_called()
