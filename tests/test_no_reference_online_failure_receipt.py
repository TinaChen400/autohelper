"""Keep the real listen-first pipeline failure as an offline counterexample."""
import json,unittest
from pathlib import Path

RUN=Path(__file__).resolve().parents[1]/'artifacts/conversation_auto/20261127_211713_783816'

class OnlineFailureReceiptTests(unittest.TestCase):
    def test_complete_A_B_and_prepared_form_still_have_missing_pipeline_input(self):
        for name in ('A','B'):
            self.assertTrue((RUN/(name+'.wav')).is_file())
            self.assertTrue(json.loads((RUN/(name+'_playback.json')).read_text())['complete_playback_observed'])
        self.assertTrue(json.loads((RUN/'form_prefetch.json').read_text())['prepared_during_analysis'])
        failure=json.loads((RUN/'pipeline_failure.json').read_text())
        self.assertEqual(failure['type'],'FileNotFoundError')
        with self.assertRaises(FileNotFoundError):
            (RUN/'rationale_transcript_observation.json').read_text()
        self.assertFalse((RUN/'submit_attempt.json').exists())

if __name__=='__main__':unittest.main()
