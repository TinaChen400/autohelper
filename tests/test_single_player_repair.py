import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from tests.test_observed_segments import capture
from audio_lab.single_player_repair import install_repair,prefix_capture
from audio_lab.segment_session import segment
from integrated_app import RecordedWorkflow
from playback import Reading
from human_mouse import Cancelled


MARKER=[['prompt','eighth-question'],['run','1']]


def fixture(folder,order,durations,broken=False):
    rows=capture(folder,order,durations)
    metadata=json.loads((folder/'session.json').read_text())
    metadata['question_marker']=MARKER
    if order==('B',):metadata['capture_kind']='single_player_repair'
    (folder/'session.json').write_text(json.dumps(metadata))
    (folder/'capture_status.json').write_text('{}')
    if broken:
        for row in rows:
            if row['readings']['B']['state']=='active':
                row['readings']['B']['current']=None
                row['readings']['B']['total']=None
        (folder/'timeline.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))


class SinglePlayerRepairTests(unittest.TestCase):
    def test_replay_b_retains_a_and_revalidates_separate_sources_in_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);fixture(folder,('A','B'),(5,7),broken=True)
            with self.assertRaises(ValueError):segment(folder)
            prefix_capture(folder)
            a=(folder/'A.wav').read_bytes()
            original=(folder/'whole.wav').read_bytes()
            replay=folder/'player_repairs'/'B_1';replay.mkdir(parents=True)
            fixture(replay,('B',),(7,))
            install_repair(folder,replay)
            manifest=segment(folder)
            self.assertEqual(manifest['player_order'],['A','B'])
            self.assertTrue(manifest['separate_clock_domains'])
            self.assertEqual((folder/'A.wav').read_bytes(),a)
            self.assertEqual((folder/'whole.wav').read_bytes(),original)
            self.assertEqual((folder/'B.wav').read_bytes(),(replay/'B.wav').read_bytes())
            with (replay/'timeline.jsonl').open('a') as out:out.write('\n')
            with self.assertRaisesRegex(ValueError,'来源已变化'):segment(folder)

    def test_other_question_replay_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);fixture(folder,('A','B'),(5,7),broken=True)
            replay=folder/'B_replay';replay.mkdir();fixture(replay,('B',),(7,))
            meta=json.loads((replay/'session.json').read_text());meta['question_marker']=[['prompt','other']]
            (replay/'session.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'身份'):install_repair(folder,replay)
            self.assertFalse((folder/'player_repair.json').exists())

    def flow(self,folder):
        flow=object.__new__(RecordedWorkflow);flow.audio_folder=folder
        flow.detector=SimpleNamespace(timer_history={'B':'stale'},player_read_cache={},timer_failures={})
        flow.mouse=Mock();flow.audio_process=None;flow.audio_log=None
        flow.follow_process=None;flow.follow_log=None;flow.capture_active=False
        readings={n:Reading('idle',d,d) for n,d in (('A',5),('B',7))}
        for name in ('verify_recovery_identity','quiet_players','prepare_first_round','status','log','stop_audio'):
            setattr(flow,name,Mock())
        flow.observe_players=Mock(return_value=(None,readings))
        flow.start_audio=Mock()
        flow.start_and_wait=Mock(side_effect=lambda *args:fixture(flow.audio_folder,('B',),(7,)))
        return flow

    def test_real_validation_failure_automatically_replays_only_b_then_returns_to_caller(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);fixture(folder,('A','B'),(5,7),broken=True)
            flow=self.flow(folder)
            with patch('audio_lab.capture_recovery.recover_capture',side_effect=ValueError('no saved complete capture')):
                flow.validate_first_round()
            flow.start_and_wait.assert_called_once_with('B',('B',))
            self.assertEqual(flow.audio_folder,folder)
            self.assertEqual(flow.b_capture_repairs_used,1)
            self.assertIsNone(flow.capture_validation_failure)
            self.assertEqual(segment(folder)['player_order'],['A','B'])

    def test_failed_b_attempt_retries_without_overwriting_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);fixture(folder,('A','B'),(5,7),broken=True)
            digest=hashlib.sha256((folder/'whole.wav').read_bytes()).hexdigest()
            flow=self.flow(folder);calls=[]
            def play(*args):
                calls.append(args)
                fixture(flow.audio_folder,('B',),(7,),broken=len(calls)==1)
            flow.start_and_wait.side_effect=play
            self.assertTrue(flow.repair_b_capture('B: 没有确认从开头播放。'))
            self.assertEqual(calls,[('B',('B',)),('B',('B',))])
            self.assertEqual(hashlib.sha256((folder/'whole.wav').read_bytes()).hexdigest(),digest)
            self.assertEqual(flow.audio_folder,folder)

    def test_cancel_or_changed_question_never_starts_replay(self):
        for fault in (Cancelled('cancelled'),RuntimeError('题目编号变化')):
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp);fixture(folder,('A','B'),(5,7),broken=True)
                flow=self.flow(folder)
                if isinstance(fault,Cancelled):flow.mouse.check_observation.side_effect=fault
                else:flow.verify_recovery_identity.side_effect=fault
                with self.assertRaises(type(fault)):flow.repair_b_capture('B: missing origin')
                flow.start_audio.assert_not_called()
                flow.start_and_wait.assert_not_called()
                self.assertEqual(flow.audio_folder,folder)

    def test_two_bad_b_replays_return_to_full_capture_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);fixture(folder,('A','B'),(5,7),broken=True)
            flow=self.flow(folder)
            flow.start_and_wait.side_effect=lambda *args:fixture(flow.audio_folder,('B',),(7,),broken=True)
            self.assertFalse(flow.repair_b_capture('B: missing origin'))
            self.assertEqual(flow.start_and_wait.call_count,2)
            self.assertFalse((folder/'player_repair.json').exists())
            self.assertEqual(flow.audio_folder,folder)


if __name__=='__main__':unittest.main()
