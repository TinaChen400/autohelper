import unittest
from task_modes import validate_review


class ConversationReviewTests(unittest.TestCase):
    def test_requires_both_complete(self):
        with self.assertRaises(ValueError):
            validate_review(True, False, {}, False, False, False)

    def test_independent_answers_and_optional_dimensions(self):
        answers = dict(naturalness='A', overall='B', human_a='真人', human_b='真人', responsiveness='Both Bad')
        result = validate_review(True, True, answers, False, False, False)
        self.assertEqual(result['speaker'], '不适用')
        self.assertEqual(result['overall'], 'B')
        self.assertEqual(result['human_a'], result['human_b'])

    def test_reference_na_does_not_apply_to_other_questions(self):
        answers = dict(naturalness='A', overall='B', human_a='AI', human_b='AI', speaker='N/A（参考无法播放）')
        self.assertEqual(validate_review(True, True, answers, True, False, True)['speaker'], answers['speaker'])
        answers['overall'] = 'N/A（参考无法播放）'
        with self.assertRaises(ValueError):
            validate_review(True, True, answers, True, False, True)

    def test_responsiveness_required_for_conversations(self):
        with self.assertRaises(ValueError):
            validate_review(True, True, dict(naturalness='A', overall='A', human_a='AI', human_b='真人'), False, False, False)
