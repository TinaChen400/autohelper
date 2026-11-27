import unittest

from audio_lab.decision_engine import pronunciation_candidate,reviewed_pronunciation


class TranscriptCoverageTests(unittest.TestCase):
    prefix='Please read every word clearly and keep the original wording. '*8
    phrase='This important sentence must remain in the recording.'
    target=prefix+phrase

    def test_long_paragraph_omission_is_not_diluted_into_both_good(self):
        candidate,alignment=pronunciation_candidate(self.target,{'A':self.target,'B':self.prefix})
        self.assertLess(alignment['B']['word_error_rate'],.15)
        self.assertEqual(candidate['judgment'],'需复核')
        self.assertFalse(candidate['evidence']['suspected_omissions']['A'])
        self.assertEqual(candidate['evidence']['suspected_omissions']['B'][0]['text'],self.phrase.lower().rstrip('.'))

    def test_two_decodes_corroborate_one_responses_missing_phrase(self):
        transcripts={'A':self.target,'B':self.prefix}
        candidate,_=reviewed_pronunciation(self.target,transcripts,transcripts)
        self.assertEqual(candidate['judgment'],'A')
        self.assertEqual(candidate['evidence']['review_method'],'two_decode_relative_alignment')

    def test_second_decode_can_clear_an_asr_only_omission(self):
        first={'A':self.target,'B':self.prefix}
        second={'A':self.target,'B':self.target}
        candidate,_=reviewed_pronunciation(self.target,first,second)
        self.assertEqual(candidate['judgment'],'Both Good')
        self.assertIn('未复现首轮疑似连续遗漏',candidate['reason'])

    def test_shared_phrase_loss_uses_auditable_fallback_after_one_review(self):
        transcripts={'A':self.prefix,'B':self.prefix}
        candidate,_=reviewed_pronunciation(self.target,transcripts,transcripts)
        self.assertEqual(candidate['judgment'],'Both Good')
        self.assertTrue(candidate['evidence']['automatic_fallback'])
        self.assertTrue(candidate['evidence']['suspected_omissions']['A'])
        self.assertFalse(candidate['evidence']['requires_listening_review'])
        self.assertEqual(candidate['uncertainty'],'high_uncertainty')


if __name__=='__main__':unittest.main()
