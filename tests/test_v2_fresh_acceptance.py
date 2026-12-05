import json,tempfile,unittest
from pathlib import Path
from scripts.report_v2_fresh_pipeline import audit

class FreshAcceptanceTests(unittest.TestCase):
    def test_stopped_or_restored_attempt_never_qualifies_as_fresh(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root);(folder/'events.jsonl').write_text('')
            (folder/'v2_events.jsonl').write_text(json.dumps({'event':'attempt_stopped'})+'\n')
            with self.assertRaisesRegex(AssertionError,'Attempt stopped'):audit(folder)
            (folder/'v2_events.jsonl').write_text('')
            (folder/'restored_evidence.json').write_text('{}')
            with self.assertRaisesRegex(AssertionError,'Restored evidence'):audit(folder)
