import unittest
from conversation_form import apply_listening_review


class ReviewedCriteriaTests(unittest.TestCase):
    def test_explicit_interaction_choices_do_not_change_origin_or_qualification(self):
        result={'validated_for_live_auto_submit':False,'judgments':{'naturalness':{'judgment':'A'}}}
        original=result
        answers={'naturalness':'A','human_a':'AI','human_b':'AI'}
        result,updated=apply_listening_review(result,answers,{'basis':'agent_online_audio_review','choice':'B','criterion_choices':{
            'responsiveness':'Both Good','naturalness':'B','human_a':'human'}})
        self.assertEqual(updated,{'overall':'B','responsiveness':'Both Good','naturalness':'B',
                                  'human_a':'AI','human_b':'AI'})
        self.assertFalse(result['validated_for_live_auto_submit'])
        self.assertEqual(answers['naturalness'],'A')
        self.assertEqual(result['judgments']['naturalness']['judgment'],'B')
        self.assertEqual(result['judgments']['naturalness']['source'],'online_agent_review')
        self.assertEqual(original['judgments']['naturalness']['judgment'],'A')
