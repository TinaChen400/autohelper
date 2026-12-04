import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from audio_lab.paired_preference_check import original_overall_flow,applicable
from audio_lab.overall_delivery_review import finalize
from tests import test_overall_delivery_bridge as fixtures


class OriginalOverallPolicyTests(unittest.TestCase):
    def profile(self):
        return {'id':'multiturn_conversation_elo_delivery','question_variant':'overall_preference_with_delivery_rationale',
                'required_answers':['overall'],'scope':'spoken_delivery'}

    def test_only_the_registered_single_overall_branch_skips_automatic_extra_audio(self):
        profile=self.profile()
        self.assertTrue(original_overall_flow(profile));self.assertFalse(applicable(profile))
        for changed in ({'id':'unknown'},{'required_answers':['naturalness','overall']},{'question_variant':'five_level'},
                        {'question_variant':'overall_preference_with_rationale'}):
            with self.subTest(changed=changed):
                other={**profile,**changed}
                self.assertFalse(original_overall_flow(other));self.assertTrue(applicable(other))

    def test_original_overall_scope_keeps_its_distinct_registered_requirements(self):
        other={**self.profile(),'id':'multiturn_conversation_elo_overall',
               'question_variant':'overall_preference_with_rationale','scope':'conversation_overall'}
        self.assertTrue(original_overall_flow(other));self.assertFalse(applicable(other))

    def test_uncertain_original_result_is_preserved_without_an_extra_model_cascade(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);result=fixtures.OverallDeliveryBridgeTests().fixture(folder)
            result.update(inference_device='cuda',task_profile=self.profile())
            record={'state':'unresolved','choice':'Unknown','text':None,'error':'Insufficient audible evidence'}
            with patch('audio_lab.overall_delivery_review.evaluate',return_value=record),patch('audio_lab.direct_overall_resolution.resolve') as extra:
                revised=finalize(folder,result)
            extra.assert_not_called()
            self.assertEqual(revised['state'],'uncertain')
            self.assertEqual(revised['judgments']['overall']['judgment'],'Unknown')
