import json
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from conversation_auto import ConversationAuto
from conversation_listening import background_replays
from conversation_local_replay import LocalReplayDriver


class LocalReplayTests(unittest.TestCase):
    def test_live_incident_now_uses_webpage_players_and_stops_before_fill(self):
        incident = json.loads((Path(__file__).parent / 'fixtures/nov26_web_short_listen/incident.json').read_text())
        self.assertEqual(incident['identity'], [['prompt', '16453844'], ['run', '33059']])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            identity = incident['identity']
            (folder / 'question_instructions.json').write_text(json.dumps({
                'identity': identity, 'schema_guard_complete': True, 'rationale_required': True}))
            for side in ('A', 'B'):
                with wave.open(str(folder / (side + '.wav')), 'wb') as audio:
                    audio.setparams((1, 2, 100, 0, 'NONE', 'not compressed'))
                    audio.writeframes(b'\0\0' * 12000)
            flow = ConversationAuto.__new__(ConversationAuto)
            flow.folder, flow.identity = folder, tuple(map(tuple, identity))
            flow.durations = {'A': 100, 'B': 104}
            flow.status, flow.event = Mock(), threading.Event()
            flow.replay_interrupted = False
            self.assertTrue(flow.configure_rationale_short_listening())
            self.assertTrue(flow.web_replays)
            driver = flow.replay_driver
            from conversation_replay import ReplayDriver
            from tests.conversation_replay_fake import VirtualPlayers
            self.assertIsInstance(driver, ReplayDriver)
            backend=VirtualPlayers(flow.durations)
            backend.mouse.check_observation=lambda:False
            flow.mouse=backend.mouse;flow.model_wait_motion=Mock()
            flow.load_source_replay_plan=Mock();flow.replay_revision=None
            driver.flow=backend;driver.clock=lambda:backend.now
            driver.stop_fast=driver.stop
            flow.analysis_process = Mock()
            flow.analysis_process.poll.return_value = None
            for _ in range(100):
                flow.analysis_tick();backend.advance(.2)
                if driver.active is not None and driver.active['phase']=='playing':break
            self.assertIsNotNone(driver.active)
            self.assertTrue(any(c['action']=='play' for c in backend.clicks))
            self.assertFalse((folder/'A_short_listen.wav').exists())
            completed = len(driver.completed)
            flow.analysis_process.poll.return_value = 0
            flow.analysis_tick()
            flow.finish_replays(0)
            self.assertFalse(driver.pending)
            self.assertEqual(len(driver.completed), completed)
            self.assertTrue(all(not p['playing'] for p in backend.players.values()))

    def test_cancel_stops_local_sound_even_with_event_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = SimpleNamespace(PlaySound=Mock())
            flow = SimpleNamespace(folder=Path(tmp), event=threading.Event())
            driver = LocalReplayDriver(flow, background_replays({'A': 20, 'B': 20}), backend=backend)
            driver.active = {'action': driver.queue[0], 'until': 10}
            flow.event.set()
            driver.tick()
            self.assertFalse(driver.pending)
            backend.PlaySound.assert_called_once_with(None, 0)
