from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np
from playback import Reading,RoundTracker,PlaybackStartMissed
from workflow import Workflow


class ABHandoverTests(unittest.TestCase):
    def test_short_successor_keeps_bounded_reader_even_after_long_predecessor(self):
        for duration in (1,6,23):
            with self.subTest(predecessor_duration=duration):self.autoplay_case(duration)

    def autoplay_case(self,duration):
        a=lambda state,current:Reading(state,current,duration)
        b=lambda state,current:Reading(state,current,2)
        frames=[{'A':a('active',0),'B':Reading('locked')},
                {'A':a('active',duration),'B':Reading('locked')},
                {'A':a('idle',duration),'B':b('active',0)},
                {'A':a('idle',duration),'B':b('active',0)},
                {'A':a('idle',duration),'B':b('active',1)},
                {'A':a('idle',duration),'B':b('idle',2)},
                {'A':a('idle',duration),'B':b('idle',2)}]
        with tempfile.TemporaryDirectory() as tmp:
            flow=object.__new__(Workflow)
            flow.settings=SimpleNamespace(player_order=('A','B'))
            flow.known_readings={'A':a('idle',duration),'B':b('idle',2)}
            flow.targets={n:SimpleNamespace(button=(5,20,30,30)) for n in ('A','B')}
            flow.directory=Path(tmp);flow.detector=Mock()
            flow.snapshot=Mock(return_value=np.zeros((80,300,3),np.uint8))
            flow.check_page=Mock();flow.log=Mock();flow.preview=Mock();flow.status=Mock()
            flow.mouse=SimpleNamespace(wait=Mock(),wait_observation=Mock())
            flow.identity=None;flow.observation_only_playback=True;flow.validation_probe_disabled=True
            flow.start_and_wait=Mock(side_effect=lambda name,expected:flow.await_chain(expected))
            flow.observe_players=Mock(side_effect=AssertionError('Must not rescan after observing B start'))
            with patch('workflow.read_players_quick',side_effect=frames) as quick:
                flow.play_first_round(dict(flow.known_readings))
            self.assertEqual(quick.call_count,7)
            flow.observe_players.assert_not_called()
            completed=[call.kwargs['expected'] for call in flow.log.call_args_list if call.args[0]=='chain_completed']
            self.assertEqual(completed,[['A'],['B']])

    def test_singleton_terminal_without_start_has_a_bounded_failure(self):
        tracker=RoundTracker(('B',),{'B':Reading('idle',2,2)})
        for at in (0,1,3):self.assertFalse(tracker.observe({'B':Reading('idle',2,2)},at))
        with self.assertRaises(PlaybackStartMissed):tracker.observe({'B':Reading('idle',2,2)},5.1)
        self.assertFalse(tracker.segments['B'].done)
