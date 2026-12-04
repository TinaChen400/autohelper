"""Dec 1 real startup incident; simulated control dispatch, no desktop input."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from workflow import Workflow,PauseUnconfirmed
from vision import Target
from integrated_app import RecordedWorkflow
from playback import CaptureRepairFailed

FIXTURE=Path(__file__).parent/'fixtures/dec01_startup_pause'

class StartupPauseIncidentTests(unittest.TestCase):
    def test_real_incident_stopped_before_first_progress_sample(self):
        events=[json.loads(line) for line in (FIXTURE/'events.jsonl').read_text(encoding='utf-8').splitlines()]
        kinds=[row['event'] for row in events]
        self.assertIn('startup_playback_reset',kinds)
        pause=next(i for i,row in enumerate(events) if row['event']=='short_preview_control' and row.get('target')=='B')
        stop=kinds.index('short_pause_unconfirmed')
        self.assertNotIn('short_pause_check',kinds[pause+1:stop])
        status=json.loads((FIXTURE/'capture_status.json').read_text(encoding='utf-8'))
        self.assertFalse(status['boundaries_confirmed'])
        self.assertEqual(status['seconds'],11.4)

    def test_slow_pause_dispatch_gets_fresh_observation_without_second_click(self):
        for responsive in (True,False):
            flow=object.__new__(Workflow);clock=[0.];state=['active']
            flow.targets={'B':Target('B',(),(10,40,20,20),'idle',1)}
            flow.snapshot=Mock(return_value=np.zeros((100,200,3),np.uint8))
            flow.check_page=Mock();flow.log=Mock();flow.status=Mock()
            flow.mouse=Mock(interference_count=0)
            flow.mouse.wait.side_effect=lambda seconds:clock.__setitem__(0,clock[0]+seconds)
            def dispatch(*args):
                clock[0]=9.
                if responsive:state[0]='idle'
            flow.preview_control=Mock(side_effect=dispatch)
            with patch('workflow.time.monotonic',side_effect=lambda:clock[0]),patch('workflow.glyph_state',side_effect=lambda *args:state[0]):
                if responsive:flow.quiet_players()
                else:
                    with self.assertRaises(PauseUnconfirmed):flow.quiet_players()
            flow.preview_control.assert_called_once()
            self.assertLess(clock[0],12)
            if responsive:self.assertGreaterEqual(flow.snapshot.call_count,4)

    def recovery_flow(self,folder):
        flow=object.__new__(RecordedWorkflow);flow.audio_folder=folder
        flow.question_marker=(('prompt','12345'),)
        flow.comparison_record=Mock(data={'question_marker':flow.question_marker})
        flow.detector=SimpleNamespace(last_task_lines=[])
        for name in ('stop_recovery_observers','stop_audio','refresh_observation_context','identify','log','on_first_round_complete'):
            setattr(flow,name,Mock())
        flow.identity_relation=Mock(return_value='same')
        flow.resume_incomplete_question=Mock(return_value=True)
        flow.repair_failed_recorder_once=Mock(return_value=False)
        return flow

    def test_missing_timeline_uses_existing_same_question_recapture_path_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'whole.wav').write_bytes(b'preserve partial PCM')
            flow=self.recovery_flow(folder)
            with patch('rating_reader.question_marker',return_value=flow.question_marker):
                self.assertTrue(flow.recover_failed_capture())
            flow.resume_incomplete_question.assert_called_once()
            flow.on_first_round_complete.assert_not_called()
            self.assertEqual((folder/'whole.wav').read_bytes(),b'preserve partial PCM')
            flow.capture_replays_used=1;flow.resume_incomplete_question.reset_mock()
            with patch('rating_reader.question_marker',return_value=flow.question_marker):
                with self.assertRaises(CaptureRepairFailed):flow.recover_failed_capture()
            flow.resume_incomplete_question.assert_not_called()

    def test_changed_question_never_recaptures_or_relabels_partial_pcm(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'whole.wav').write_bytes(b'original')
            flow=self.recovery_flow(folder);flow.identity_relation.return_value='different'
            flow.mouse=Mock()
            with patch('rating_reader.question_marker',return_value=(('prompt','99999'),)):
                self.assertFalse(flow.recover_failed_capture())
            flow.resume_incomplete_question.assert_not_called()
            self.assertEqual((folder/'whole.wav').read_bytes(),b'original')
