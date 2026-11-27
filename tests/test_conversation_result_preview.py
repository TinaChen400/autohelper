import unittest
from conversation_result_preview import rationale_preview

class ResultPreviewTests(unittest.TestCase):
    def test_ready_text_is_exact_and_not_an_internal_score_reason(self):
        result={'judgments':{'overall':{'reason':'internal diagnostic'}},
                'overall_delivery_review':{'state':'ready','text':'A sounds less rushed when answering the question.'}}
        self.assertEqual(rationale_preview(result),'本题 rationale（评分理由）：\nA sounds less rushed when answering the question.')

    def test_unresolved_text_is_not_presented_as_finished(self):
        result={'judgments':{'overall':{}},'overall_delivery_review':{'state':'unresolved','text':'Stale draft'}}
        self.assertNotIn('Stale draft',rationale_preview(result))

    def test_source_only_form_has_no_rationale(self):
        self.assertEqual(rationale_preview({'judgments':{'human_a':{}}}),'本题无需填写 rationale。')

    def test_five_field_rationale_is_shown(self):
        self.assertIn('Current text',rationale_preview({'judgments':{'overall':{}},
            'five_field_review':{'state':'candidate_ready','text':'Current text'}}))
