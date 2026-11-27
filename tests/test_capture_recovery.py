import json
from pathlib import Path
import shutil
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from audio_lab.capture_recovery import recover_capture
from continuous_runner import ContinuousRunner
from playback import CaptureRepairFailed
from integrated_app import RecordedWorkflow

ROOT=Path(__file__).resolve().parents[1]
INCIDENT=ROOT/'audio_lab'/'sessions'/'integrated_session_20261014_134331_754114'


class CaptureRecoveryTests(unittest.TestCase):
    def incident_copy(self,folder):
        if not (INCIDENT/'recovery_attempts'/'failed_1'/'whole.wav').exists():
            self.skipTest('Local incident fixture unavailable')
        archive=folder/'recovery_attempts'/'failed_1';archive.mkdir(parents=True)
        for name in ('whole.wav','timeline.jsonl','capture_status.json'):
            shutil.copy2(INCIDENT/'recovery_attempts'/'failed_1'/name,archive/name)
        shutil.copy2(INCIDENT/'session.json',folder/'session.json')
        # Retry interrupted before its first usable visual sample.
        (folder/'whole.wav').write_bytes(b'interrupted replacement')
        return archive

    def test_missing_current_timeline_restores_complete_archive_with_its_own_clock(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);archive=self.incident_copy(folder)
            source=recover_capture(folder)
            self.assertEqual(source,archive)
            for name in ('whole.wav','timeline.jsonl','capture_status.json'):
                self.assertEqual((folder/name).read_bytes(),(archive/name).read_bytes())
            for name in ('Input.wav','A.wav','B.wav'):
                self.assertGreater((folder/name).stat().st_size,44)
            receipt=json.loads((folder/'capture_restored.json').read_text(encoding='utf-8'))
            self.assertEqual((Path(receipt['interrupted_capture'])/'whole.wav').read_bytes(),b'interrupted replacement')
            self.assertTrue(receipt['whole_attempt_restored'])

    def test_invalid_or_other_question_archive_cannot_overwrite_current_capture(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);archive=self.incident_copy(folder)
            origin=json.loads((folder/'session.json').read_text(encoding='utf-8'))
            origin['question_marker']=[['prompt','different']]
            (archive/'session.json').write_text(json.dumps(origin))
            with self.assertRaisesRegex(ValueError,'身份'):recover_capture(folder)
            self.assertEqual((folder/'whole.wav').read_bytes(),b'interrupted replacement')
            self.assertFalse((folder/'timeline.jsonl').exists())

    def test_archived_capture_can_reach_analysis_through_actual_recovery_method(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);self.incident_copy(folder)
            flow=object.__new__(RecordedWorkflow)
            flow.audio_folder=folder;flow.capture_validation_failure='A clock'
            flow.question_marker=(('prompt','107737'),)
            flow.comparison_record=Mock(data={'question_marker':flow.question_marker})
            flow.detector=SimpleNamespace(last_task_lines=[])
            flow.identity_relation=Mock(return_value='same')
            for name in ('stop_recovery_observers','stop_audio','refresh_observation_context',
                         'identify','log','on_first_round_complete'):
                setattr(flow,name,Mock())
            with patch('rating_reader.question_marker',return_value=flow.question_marker):
                self.assertTrue(flow.recover_failed_capture())
            flow.on_first_round_complete.assert_called_once()
            self.assertIsNone(flow.capture_validation_failure)

    def test_exhausted_invalid_captures_stop_instead_of_retrying_forever(self):
        event=threading.Event()
        flow=SimpleNamespace(finished=threading.Event(),round_captured=False,remote_submitted=False,
            capture_repair_pending=True,recover_failed_capture=Mock(side_effect=CaptureRepairFailed('bad captures')),
            stop_audio=Mock(),stop_recovery_observers=Mock(),log=Mock())
        runner=ContinuousRunner(event,Mock(),Mock(return_value=flow),lambda:True,lambda:False)
        runner.wait=Mock()
        runner.run()
        flow.recover_failed_capture.assert_called_once()
        runner.wait.assert_not_called()
        self.assertTrue(event.is_set());self.assertTrue(flow.finished.is_set())


if __name__=='__main__':unittest.main()
