"""The ordinary overall form must not bypass the delivery tie protection."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
from tests import test_overall_delivery_bridge as bridge
from audio_lab.paired_preference_check import applicable,build,assess
from audio_lab.overall_delivery_review import finalize,concise_rationale_valid,load_review


class OverallTieScopeTests(unittest.TestCase):
    def fixture(self,folder):
        result=bridge.OverallDeliveryBridgeTests().fixture(folder)
        result['task_profile'].update(scope='conversation_overall',speaker_mode='two_speaker')
        result['inference_device']='cuda'
        return result

    def test_ordinary_overall_form_cannot_skip_original_audio_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            self.assertTrue(applicable(result['task_profile']))
            self.assertFalse(assess(folder,result['task_profile'],result['audio_sha256'],'Both Good')['supported'])
            reviewer=Mock();reviewer.ask.side_effect=[{'choice':'Both Good','coverage':{n:[{'start':0.,'end':4.}] for n in 'AB'}} for _ in range(2)]
            row=build(folder,reviewer,preference_scope='conversation_overall')
            self.assertTrue(assess(folder,result['task_profile'],result['audio_sha256'],'Both Good')['supported'])
            self.assertTrue(all(c.kwargs['preference_scope']=='conversation_overall' for c in reviewer.ask.call_args_list))
            row['preference_scope']='spoken_delivery'
            (folder/'paired_audio_tie_check.json').write_text(json.dumps(row))
            self.assertFalse(assess(folder,result['task_profile'],result['audio_sha256'],'Both Good')['supported'])

    def test_ordinary_overall_good_tie_enters_stronger_review_and_conflict_clears_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            with patch('audio_lab.overall_delivery_review.evaluate',return_value={'state':'ready','choice':'Both Good','text':'old generic'}), \
                    patch('audio_lab.direct_overall_resolution.resolve',return_value={'state':'unresolved','error':'opposite mapped choices'}) as review:
                revised=finalize(folder,result)
            review.assert_called_once()
            self.assertEqual(revised['judgments']['overall']['judgment'],'Unknown')
            self.assertIsNone(revised['overall_delivery_review']['text'])
            self.assertEqual(revised['overall_delivery_review']['previous_review_candidate']['choice'],'Both Good')

    def test_cached_note_only_tie_cannot_be_restored_as_approved(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            (folder/'overall_delivery_review.json').write_text(json.dumps({'choice':'Both Good','state':'ready'}))
            self.assertIsNone(load_review(folder,result))

    def test_actual_repeated_generic_reasons_are_rejected(self):
        for text in ('Both versions sound enthusiastic and use pauses to stress important parts.',
                     'Both recordings have a soothing tone with well-timed pauses that make the advice feel more impactful.'):
            self.assertFalse(concise_rationale_valid(text,'Both Good',{}))
        self.assertTrue(concise_rationale_valid('Both pause before the question and brighten their tone at the ending.','Both Good',{}))


if __name__=='__main__':unittest.main()
