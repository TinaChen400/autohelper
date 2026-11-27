import unittest
from unittest.mock import Mock
import numpy as np
from audio_lab.independent_style import compare_ratings,parse_rating,recording_key,annotate_single
from audio_lab.style_annotations import measured_pace_choice


class IndependentStyleTests(unittest.TestCase):
    def test_single_score_comparison_is_symmetric_and_does_not_force_a_tie(self):
        for a in [None,0,1,2,3,4]:
            for b in [None,0,1,2,3,4]:
                x={'score':a};y={'score':b}
                first=compare_ratings(x,y);reverse=compare_ratings(y,x)
                self.assertEqual(first,{'A':'B','B':'A'}.get(reverse,reverse))
        self.assertEqual(compare_ratings({'score':4},{'score':4}),'Unknown')
        self.assertEqual(compare_ratings({'score':float('nan')},{'score':3}),'Unknown')

    def test_invalid_model_annotations_never_become_labels(self):
        for raw in ['{"score":true,"evidence":"a long enough explanation"}',
                    '{"score":5,"evidence":"a long enough explanation"}',
                    '{"score":4,"evidence":"short"}','CHOICE: A']:
            self.assertIsNone(parse_rating(raw)['score'])
        self.assertEqual(parse_rating('```json\n{"score":3,"evidence":"Some audible evidence is described."}\n```')['score'],3)

    def test_coverage_is_complete_and_key_binds_audio_and_requirement(self):
        audio=np.ones(28*16000,dtype=np.float32);engine=Mock()
        engine.generate_content.return_value='{"score":2,"evidence":"Uncertain how closely the requested style matches."}'
        r=annotate_single(engine,audio,'Speak slowly.')
        self.assertEqual(r['coverage'],[[0.,14.],[14.,28.]])
        self.assertFalse(r['automatic_submission_qualified'])
        self.assertEqual(r['annotation_source'],'model_candidate_not_human_label')
        self.assertNotEqual(recording_key(audio,'Speak slowly.'),recording_key(audio,'Speak quickly.'))

    def test_pace_only_evidence_cannot_decide_an_unverified_or_complex_style(self):
        m={'A':{'speech_extent_seconds':20},'B':{'speech_extent_seconds':10}}
        self.assertEqual(measured_pace_choice('Speak very slowly and deliberately.',m,same_content_verified=True),'A')
        self.assertEqual(measured_pace_choice('Speak very quickly and briskly.',m,same_content_verified=True),'B')
        self.assertEqual(measured_pace_choice('Speak very quickly and briskly.',m),'Unknown')
        self.assertEqual(measured_pace_choice('Speak slowly with a haughty southern accent.',m,same_content_verified=True),'Unknown')
        self.assertEqual(measured_pace_choice('Speak slowly.',{'A':{'speech_extent_seconds':10},'B':{'speech_extent_seconds':10}},same_content_verified=True),'Unknown')


if __name__=='__main__':unittest.main()
