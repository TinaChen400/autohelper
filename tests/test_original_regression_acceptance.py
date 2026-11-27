import unittest
from scripts.check_original_audio_regressions import rationale_style_check

class AcceptanceTests(unittest.TestCase):
    def test_successful_typing_does_not_qualify_score_based_template(self):
        text="I prefer A based on the audio naturalness model: A scores 3.623/5 versus B's 3.591/5. No specific pacing or tone difference was verified."
        result=rationale_style_check(text)
        self.assertFalse(result['passed'])
        self.assertEqual(len(result['failures']),2)

    def test_swapped_letters_and_scores_do_not_make_a_new_reason(self):
        old='A has a score of 3.6/5 and B has 3.5/5.'
        new='B has a score of 2.8/5 and A has 2.7/5.'
        self.assertIn('recycled_template_across_questions',rationale_style_check(new,[old])['failures'])

    def test_plain_comparison_can_pass_wording_audit_without_claiming_audio_verification(self):
        result=rationale_style_check('B speaks at a steadier pace, while A has long pauses that break up the reply.')
        self.assertTrue(result['passed'])
        self.assertIn('not a fresh',result['scope'])
