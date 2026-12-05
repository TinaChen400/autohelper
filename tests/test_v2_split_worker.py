import json,tempfile,unittest,subprocess
from pathlib import Path
from unittest.mock import Mock
from v2_single_worker import collect_notes

class SplitWorkerTests(unittest.TestCase):
    def test_audio_child_must_exit_successfully_before_notes_are_returned(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root);(folder/'conversation_review.json').write_text(json.dumps({'state':'uncertain'}))
            run=Mock();self.assertEqual(collect_notes(folder,run),{'state':'uncertain'})
            self.assertTrue(run.call_args.kwargs['check'])
            self.assertEqual(run.call_args.kwargs['env']['AUTOHELPER_V2_AUDIO_CHILD'],'1')
            self.assertTrue(json.loads((folder/'v2_audio_stage_exit.json').read_text())['audio_child_exited'])
    def test_failed_audio_child_cannot_publish_exit_success_or_enter_text_stage(self):
        with tempfile.TemporaryDirectory() as root:
            run=Mock(side_effect=subprocess.CalledProcessError(1,['audio']))
            with self.assertRaises(subprocess.CalledProcessError):collect_notes(Path(root),run)
            record=json.loads((Path(root)/'v2_audio_stage_exit.json').read_text())
            self.assertEqual(record['exit_code'],1)
            self.assertFalse(record['text_started_after_audio_exit'])
            self.assertEqual(json.loads((Path(root)/'analysis_progress.json').read_text())['state'],'audio_child_failed')
