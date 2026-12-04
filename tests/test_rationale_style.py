import unittest
from rationale_style import comparisons
from justification_content import brief_reason


class RationaleStyleTests(unittest.TestCase):
    def test_plain_wording_keeps_the_actual_comparison(self):
        from rationale_voice import plain_words
        self.assertEqual(plain_words('A has a constant pace, while B has choppy delivery.'),
                         'A has a steady pace, while B has choppy speech.')
        text='B pauses after the question, while A keeps going.'
        self.assertEqual(plain_words(text),text)

    def test_user_comparison_style_requires_verified_delivery_observations(self):
        evidence={'delivery_observations':[{'side':'A','cue':'too_fast','verified':True}]}
        result=comparisons('B',evidence)
        self.assertEqual(result[0],'A speaks too fast. B has a more natural pace.')
        self.assertGreater(len(result),1)
        evidence['delivery_observations'][0]['verified']=False
        self.assertEqual(comparisons('B',evidence),[])

    def test_swapped_sides_and_single_speaker_never_invent_next_speaker(self):
        observation={'delivery_observations':[{'side':'A','cue':'better_turn_transition','verified':True}]}
        self.assertEqual(comparisons('A',observation,{'speaker_count':1}),[])
        self.assertIn('next speaker',comparisons('A',observation,{'speaker_count':2})[0])
        observation={'delivery_observations':[{'side':'B','cue':'robotic','verified':True}]}
        self.assertEqual(comparisons('A',observation)[0],'B sounds robotic. A sounds more natural overall.')

    def test_measured_pauses_need_matching_content(self):
        data={'timing':{'A':{'duration':10,'longest_quiet_gap':1,'internal_quiet_gaps':4},
                        'B':{'duration':10,'longest_quiet_gap':.2,'internal_quiet_gaps':1}}}
        self.assertEqual(comparisons('B',data),[])
        data['paired_transcripts']={'A':'This is the same sentence spoken twice.',
                                    'B':'This is the same sentence spoken twice.'}
        self.assertIn('A has more long pauses.',comparisons('B',data)[0])

    def test_no_evidence_does_not_generate_pace_tone_or_interest_claims(self):
        reason=brief_reason({'overall':{'judgment':'A'}},{'overall':'A'},
            'Explain your overall preference in at least 50 characters.',
            context={'context_variant':'audio_only'},minimum=50)
        for word in ('robotic','fast','slow','tone','attention','engaging','tiring'):
            self.assertNotIn(word,reason)


class EvidenceReasonTests(unittest.TestCase):
    def test_naturalness_fallback_is_plain_without_invented_specific_traits(self):
        from rationale_style import evidence_reason
        result=evidence_reason('A',{'naturalness':{'evidence':{'A':3.131,'B':2.678}}},{})
        self.assertIn('natural',result)
        for term in ('model','scores','based on','delivery','constant','pace','tone','pauses'):
            self.assertNotIn(term,result)

    def test_missing_nonfinite_tie_and_opposite_evidence_cannot_fill(self):
        from rationale_style import evidence_reason
        for scores in ({},{'A':float('nan'),'B':3},{'A':3,'B':3},{'A':2,'B':4}):
            with self.assertRaises(ValueError):
                evidence_reason('A',{'naturalness':{'evidence':scores}},{})

    def test_history_changes_words_without_changing_evidence_or_winner(self):
        from rationale_style import evidence_reason
        judgment={'naturalness':{'evidence':{'A':3.131,'B':2.678}}}
        first=evidence_reason('A',judgment,{})
        second=evidence_reason('A',judgment,{},recent=[first])
        self.assertNotEqual(first,second)
        self.assertIn('A',second)
        self.assertNotIn('delivery',second)

    def test_supported_pause_comparison_precedes_score_fallback(self):
        from rationale_style import evidence_reason
        data={'timing':{'A':{'duration':10,'longest_quiet_gap':1,'internal_quiet_gaps':4},
                        'B':{'duration':10,'longest_quiet_gap':.2,'internal_quiet_gaps':1}},
              'paired_transcripts':dict.fromkeys(('A','B'),'This is the same sentence spoken twice.')}
        result=evidence_reason('B',{'naturalness':{'evidence':{'A':2.8,'B':3.1}}},data)
        self.assertIn('A has more long pauses',result)


class SpokenObservationWordingTests(unittest.TestCase):
    def test_current_listening_reason_needs_no_matching_model_score(self):
        from rationale_style import evidence_reason
        for cue in ('natural_emphasis','emotion_fits_content','fuller_articulation','natural_pauses'):
            data={'delivery_observations':[{'side':'A','cue':cue,'verified':True}]}
            recent=[]
            for _ in range(3):
                text=evidence_reason('A',{},data,recent=recent)
                self.assertNotIn(text,recent)
                self.assertIn('A',text)
                recent.append(text)
            data['delivery_observations'][0]['verified']=False
            with self.assertRaises(ValueError):evidence_reason('A',{},data)

    def test_existing_cue_varies_without_inventing_other_traits(self):
        from rationale_style import evidence_reason
        data={'delivery_observations':[{'side':'B','cue':'unnatural_pacing','verified':True}]}
        first=evidence_reason('A',{},data)
        second=evidence_reason('A',{},data,recent=[first])
        self.assertNotEqual(first,second)
        for word in ('stress','emotion','pronunciation','fuller'):
            self.assertNotIn(word,second)


class ExhaustedWordingHistoryTests(unittest.TestCase):
    def test_full_history_never_locks_onto_one_fixed_reason(self):
        from rationale_style import evidence_reason
        cases=[({'naturalness':{'evidence':{'A':3.2,'B':2.8}}},{}),
               ({},{'delivery_observations':[{'side':'A','cue':'natural_pauses','verified':True}]})]
        for judgments,data in cases:
            recent=[]
            for _ in range(24):
                text=evidence_reason('A',judgments,data,recent=recent[-20:])
                if recent:self.assertNotEqual(text,recent[-1])
                recent.append(text)
            self.assertGreaterEqual(len(set(recent)),3)


class UserDecemberExamplesTests(unittest.TestCase):
    def test_combines_only_present_cues_and_does_not_copy_user_examples(self):
        from rationale_style import evidence_reason
        examples={'B has better pausing, stress and flow.','I prefer B. It sounds fuller, with better pacing.'}
        for cues in (('natural_pauses','natural_emphasis','smooth_flow'),('fuller_articulation','natural_pacing')):
            data={'delivery_observations':[{'side':'B','cue':cue,'verified':True} for cue in cues]}
            recent=[]
            for _ in range(4):
                text=evidence_reason('B',{},data,recent=recent)
                self.assertNotIn(text,examples)
                self.assertNotIn(text,recent)
                self.assertGreaterEqual(len(text),50)
                recent.append(text)
            if 'natural_emphasis' not in cues:self.assertNotIn('stress',recent[0])
