import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import wave

import numpy as np

from audio_lab.quick_delivery import measure,load_timing_evidence
from justification_content import contextual_reason,brief_reason,MAX_REASON_CHARS


class QuickDeliveryTests(unittest.TestCase):
    def test_production_reason_requires_specific_evidence_not_higher_mos(self):
        from justification_content import supported_reason
        judgments={'naturalness':{'judgment':'B','evidence':{'A':3.248,'B':3.772}}}
        with self.assertRaises(ValueError):
            supported_reason(judgments,dict(naturalness='B',overall='B'),
                'Explain both ratings.',{'target_text':'Current reading.'},
                {'state':'needs_review','observations':[]})

    def test_general_reason_has_48_variants_per_scope_and_uses_task_context(self):
        from justification_content import _preference_options
        for kind in ('naturalness','overall','all_dimensions'):
            options=_preference_options('B',kind)
            self.assertEqual(len(set(options)),48)
            self.assertTrue(all(20<=len(t)<=MAX_REASON_CHARS and t.isascii() for t in options))
        choices=dict(naturalness='A',overall='A')
        def reason(target,recent=()):
            return brief_reason({},choices,'Explain both ratings.',{'target_text':target},recent=recent)
        first=reason('First reading.')
        self.assertEqual(first,reason('First reading.'))
        self.assertNotEqual(first,reason('First reading.',(first,)))
        self.assertGreater(len({reason('Sample '+chr(65+n//26)+chr(65+n%26)+'.') for n in range(100)}),35)
        self.assertNotIn('I prefer A for naturalness.',{reason(f'Reading number {n}.') for n in range(100)})

    def test_reason_catalog_has_independent_content_and_selects_relevant_aspect(self):
        from justification_content import PREFERENCE_REASONS,_passage_reason_tags
        self.assertEqual(len(PREFERENCE_REASONS),48)
        bodies=[text.removeprefix('{winner} ') for _,text in PREFERENCE_REASONS]
        self.assertEqual(len(set(bodies)),48)
        self.assertFalse(any('overall' in text or 'both' in text for text in bodies))
        for target,tag in [('What happened?','question'),('Visit our event!','promo'),
                           ('The protein molecule binds.','technical'),('Step 1 uses 20 units.','numeric')]:
            text=brief_reason({},dict(naturalness='B',overall='B'),'Explain your ratings.',{'target_text':target})
            self.assertIn(tag,_passage_reason_tags(target))
            relevant={t.format(winner='B') for k,t in PREFERENCE_REASONS if k in _passage_reason_tags(target)}
            self.assertIn(text,relevant)
            next_text=brief_reason({},dict(naturalness='B',overall='B'),'Explain your ratings.',{'target_text':target},recent=(text,))
            self.assertNotEqual(text,next_text)

    def test_brief_scope_variants_stay_above_minimum_without_long_filler(self):
        choices=dict(naturalness='A',overall='B')
        for question in ('Explain naturalness.','Explain your overall preference.','Explain both ratings.'):
            text=brief_reason({},choices,question)
            self.assertTrue(20<=len(text.encode('ascii'))<=60,text)
            self.assertNotIn('as a whole',text)

    def test_actual_input_reason_is_short_plain_and_bound_to_selected_output(self):
        target='A short reading.'
        evidence={'target_text':target,'timing':{
            'A':dict(duration=49,internal_quiet_gaps=7,longest_quiet_gap=.6),
            'B':dict(duration=48,internal_quiet_gaps=4,longest_quiet_gap=.6)}}
        args=({},dict(naturalness='B',overall='B'),'Explain both ratings.',{'target_text':target},evidence)
        text=brief_reason(*args)
        self.assertEqual(text,'B has fewer long quiet gaps.')
        self.assertTrue(20<=len(text.encode('ascii'))<=60)
        for forbidden in ('detected','measured','AI','0.35','@','#','7','4'):
            self.assertNotIn(forbidden,text)
        evidence['target_text']='Different reading.'
        self.assertNotIn('quiet gaps',brief_reason(*args))

    def test_localized_quote_must_occur_in_current_passage(self):
        target='The signed loan contract is ready.'
        local={'state':'supported','target_text':target,'observations':[{
            'kind':'mid_phrase_pause','more_continuous':'B','less_fluent':'A',
            'phrase':'invented purple banana',
            'pause':dict(start=1,end=2,seconds=1),'counterpart_pause_seconds':0,
            'checks':['independent_word_alignment','punctuation_excluded','silero_vad_gap','low_energy_gap']}]}
        choices=dict(naturalness='B',overall='B')
        judgments={k:{'judgment':v} for k,v in choices.items()}
        text=contextual_reason(judgments,choices,'Explain your ratings.',{'target_text':target},local)
        self.assertNotIn('invented purple banana',text)
        self.assertNotIn('mid-phrase',text)

    def test_remote_layout_symbols_and_page_ids_do_not_leak_into_reason(self):
        text=contextual_reason({},dict(naturalness='B',overall='B'),
            'Explain your ratings.',{'target_text':'Prompt #13519757 Run #27120'})
        for token in ('@','"','#','Prompt','Run','13519757','27120'):
            self.assertNotIn(token,text)
        passage=contextual_reason({},dict(naturalness='B',overall='B'),
            'Explain your ratings.',{'target_text':'Prompt #13519757 Run #27120 The signed loan contract is ready.'})
        self.assertNotIn('signed loan contract',passage)
        self.assertNotIn('#',passage)

    def test_pcm_measurements_exclude_edge_silence_and_count_internal_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'A.wav';rate=8000
            tone=(np.sin(np.arange(rate)*2*np.pi*220/rate)*10000).astype('<i2')
            pcm=np.concatenate([np.zeros(rate,dtype='<i2'),tone,
                np.zeros(rate//2,dtype='<i2'),tone,np.zeros(rate,dtype='<i2')])
            with wave.open(str(path),'wb') as out:
                out.setparams((1,2,rate,0,'NONE','not compressed'));out.writeframes(pcm.tobytes())
            data=measure(path)
            self.assertEqual(data['internal_quiet_gaps'],1)
            self.assertAlmostEqual(data['longest_quiet_gap'],.5,delta=.03)
            self.assertEqual(data['duration'],4.5)
            self.assertEqual(data['clipped_fraction'],0)
            (Path(tmp)/'B.wav').write_bytes(path.read_bytes())
            (Path(tmp)/'task_context.json').write_text(json.dumps({'target_text':'This reading.'}))
            evidence=load_timing_evidence(SimpleNamespace(audio_folder=tmp))
            self.assertEqual(evidence['target_text'],'This reading.')
            self.assertEqual(set(evidence['audio_sha256']),{'A','B'})

    def test_current_passage_and_measured_gaps_produce_specific_stable_reason(self):
        target='The home equity disclosure lists a variable rate.'
        evidence={'target_text':target,'timing':{
            'A':dict(duration=8,internal_quiet_gaps=1,longest_quiet_gap=.4,clipped_fraction=0),
            'B':dict(duration=11,internal_quiet_gaps=4,longest_quiet_gap=1.2,clipped_fraction=0)}}
        args=({},dict(naturalness='A',overall='A'),'Why does one output win on every dimension?',{'target_text':target},evidence)
        text=contextual_reason(*args)
        self.assertNotIn('home equity',text)
        self.assertIn('A 0.4s, B 1.2s',text)
        self.assertIn('No clipping was detected in either recording',text)
        self.assertEqual(text,contextual_reason(*args))
        self.assertLessEqual(len(text),MAX_REASON_CHARS)
        self.assertTrue(text.isascii())
        self.assertNotIn('mispronoun',text)
        evidence['timing']['B']['clipped_fraction']=.01
        self.assertNotIn('No clipping was detected in either recording',contextual_reason(*args))
        evidence['target_text']='Another question'
        self.assertNotIn('quiet gaps',contextual_reason(*args))

    def test_different_content_changes_reason_without_inventing_observations(self):
        choices=dict(naturalness='B',overall='B')
        texts=[contextual_reason({},choices,'Explain your ratings.',{'target_text':target})
               for target in ('Best trip ever! Amazing people and culture!',
                              'The two main bacterial phyla are Bacteroidetes and Firmicutes.')]
        for text in texts:
            self.assertNotIn('Best trip',text)
            self.assertNotIn('bacterial',text)
            self.assertIn('B',text)
            self.assertNotIn('stress',text)
            self.assertNotIn('pause',text)

    def test_response_labels_remain_uppercase_inside_contextual_sentence(self):
        text=contextual_reason({},dict(naturalness='A',overall='A'),
            'Why does one output clearly win (or tie) on every dimension?(min 20 characters)',
            {'target_text':'The two main bacterial phyla in the human gut are Bacteroidetes and Firmicutes.'})
        self.assertIn('A is my preference',text)
        self.assertNotIn('a is my preference',text)

    def test_specific_word_question_does_not_get_unrelated_timing_claim(self):
        text=contextual_reason({},dict(naturalness='A',overall='A'),
            'Which word has unnatural stress?',{'target_text':'A short reading.'})
        self.assertIn('no verified word-level difference',text)

