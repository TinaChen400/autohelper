"""No model inference: guard narrator ties and bounded contrast review."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
from tests import test_overall_delivery_bridge as bridge
from tests import test_direct_overall_resolution as direct_tests
from audio_lab.paired_preference_check import applicable,build,assess
from audio_lab.overall_delivery_review import finalize


class NarratorContrastTests(unittest.TestCase):
    def result(self,folder):
        result=bridge.OverallDeliveryBridgeTests().fixture(folder)
        result['task_profile']['speaker_mode']='single_narrator'
        result['inference_device']='cuda'
        return result

    def test_narrator_spoken_delivery_is_included_without_changing_other_rubrics(self):
        self.assertTrue(applicable({'scope':'spoken_delivery','speaker_mode':'single_narrator','required_answers':['overall']}))
        self.assertTrue(applicable({'scope':'conversation_overall','speaker_mode':'single_narrator','required_answers':['overall']}))
        self.assertFalse(applicable({'scope':'voice_identity','speaker_mode':'single_narrator','required_answers':['overall']}))

    def test_narrator_pair_compares_whole_audio_both_orders_and_rejects_role_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.result(folder)
            reviewer=Mock();reviewer.ask.side_effect=[{'choice':c,'coverage':{n:[{'start':0.,'end':4.}] for n in 'AB'}} for c in ('B','A')]
            row=build(folder,reviewer,speaker_mode='single_narrator')
            self.assertEqual(reviewer.ask.call_count,2)
            self.assertTrue(all(c.kwargs=={'speaker_mode':'single_narrator'} for c in reviewer.ask.call_args_list))
            audit=assess(folder,result['task_profile'],row['audio_sha256'],'Both Good')
            self.assertFalse(audit['supported']);self.assertEqual(audit['consistent_choice'],'B')
            row['speaker_mode']='two_speaker'
            (folder/'paired_audio_tie_check.json').write_text(json.dumps(row))
            self.assertFalse(assess(folder,result['task_profile'],result['audio_sha256'],'Both Good')['supported'])

    def test_initial_good_tie_requests_one_stronger_pass_and_accepts_supported_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.result(folder)
            initial={'state':'ready','choice':'Both Good','text':'Both sound soothing.'}
            stronger={'state':'ready','choice':'B','text':'B places the emphasis more naturally in the final invitation.'}
            with patch('audio_lab.overall_delivery_review.evaluate',return_value=initial), \
                    patch('audio_lab.direct_overall_resolution.resolve',return_value=stronger) as review:
                revised=finalize(folder,result)
            review.assert_called_once()
            self.assertEqual(revised['judgments']['overall']['judgment'],'B')
            self.assertEqual(revised['overall_delivery_review']['previous_review_candidate']['choice'],'Both Good')

    def test_failed_difference_review_clears_old_tie_instead_of_forcing_a_or_b(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.result(folder)
            with patch('audio_lab.overall_delivery_review.evaluate',return_value={'state':'ready','choice':'Both Good','text':'generic'}), \
                    patch('audio_lab.direct_overall_resolution.resolve',return_value={'state':'unresolved','error':'order conflict'}):
                revised=finalize(folder,result)
            self.assertEqual(revised['judgments']['overall']['judgment'],'Unknown')
            self.assertIsNone(revised['overall_delivery_review']['text'])
            self.assertEqual(revised['state'],'uncertain')

    def test_actual_equivalence_can_remain_a_tie_after_stronger_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.result(folder)
            with patch('audio_lab.overall_delivery_review.evaluate',return_value={'state':'ready','choice':'Both Good'}), \
                    patch('audio_lab.direct_overall_resolution.resolve',return_value={'state':'ready','choice':'Both Good','text':'Both place emphasis and pauses naturally at the same moments.'}):
                revised=finalize(folder,result)
            self.assertEqual(revised['judgments']['overall']['judgment'],'Both Good')

    def test_directional_candidate_does_not_trigger_unnecessary_stronger_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.result(folder)
            with patch('audio_lab.overall_delivery_review.evaluate',return_value={'state':'ready','choice':'A','text':'supported contrast'}), \
                    patch('audio_lab.direct_overall_resolution.resolve') as review:
                finalize(folder,result)
            review.assert_not_called()

    def test_successful_stronger_narrator_result_is_reused_without_loading_model(self):
        from audio_lab.direct_overall_resolution import resolve
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result,reviewer,call,_=direct_tests.DirectOverallResolutionTests().fixture(folder)
            result['task_profile']['speaker_mode']='single_narrator'
            row=resolve(folder,result,reviewer_factory=lambda:reviewer,call=call)
            self.assertEqual(row['state'],'ready')
            self.assertEqual(row['speaker_mode'],'single_narrator')
            factory=Mock(side_effect=AssertionError('Must not load a model for a verified cached result'))
            self.assertEqual(resolve(folder,result,reviewer_factory=factory,call=call),row)
            factory.assert_not_called()

    def test_guidance_compares_context_and_never_rewards_speed_or_loudness_alone(self):
        from audio_lab.delivery_rubric import NARRATOR_CONTRAST_GUIDANCE
        for clause in ('SINGLE-NARRATOR','matching words','emphasis','phrase boundaries','Unknown','never invent'):
            self.assertIn(clause,NARRATOR_CONTRAST_GUIDANCE)


if __name__=='__main__':unittest.main()
