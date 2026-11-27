"""Rationale-only alternating short listens; virtual players, no native input."""
import json,random,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from conversation_auto import ConversationAuto,AnalysisResultReady
from conversation_replay import ReplayDriver
from conversation_listening import background_replays
from tests.conversation_replay_fake import VirtualPlayers

class RationaleBackgroundListeningTests(unittest.TestCase):
    def test_random_positions_and_lengths_stay_inside_both_recordings(self):
        rng=random.Random(19);actions=[]
        for index in range(20):
            pair=background_replays({'A':80,'B':93},index,rng=rng)
            self.assertEqual([a.player for a in pair],['A','B'])
            for action in pair:
                self.assertGreaterEqual(action.start,0)
                self.assertLessEqual(action.end,{'A':80,'B':93}[action.player])
                self.assertTrue(2.99<=action.end-action.start<=7.01)
            actions.extend(pair)
        self.assertGreater(len({round(a.end-a.start,2) for a in actions}),20)
        self.assertGreater(len({a.start for a in actions}),20)
        tiny=background_replays({'A':2,'B':.001},rng=rng)
        self.assertEqual([(a.start,a.end) for a in tiny],[(0.,2.),(0.,.001)])

    def test_pause_between_sides_yields_without_blocking_model_completion(self):
        backend=VirtualPlayers();rng=random.Random(19)
        driver=ReplayDriver(backend,background_replays(backend.durations),lambda:backend.now,short_pause_rng=rng)
        for _ in range(100):
            driver.tick();backend.advance(.1)
            if driver.completed:break
        self.assertEqual([a['player'] for a in driver.completed],['A'])
        self.assertGreater(driver.next_replay_at,backend.now)
        clicks=len(backend.clicks);driver.tick()
        self.assertEqual(len(backend.clicks),clicks)
        driver.queue.clear();driver.stop()
        self.assertFalse(driver.pending)

    def flow(self,folder,rationale=True,identity=None):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.folder=Path(folder);flow.identity=(('prompt','16453538'),('run','31435'))
        flow.durations={'A':27,'B':27};flow.status=Mock();flow.event=threading.Event()
        flow.background_listening=False;flow.web_replays=False;flow.replay_interrupted=False;flow.replay_revision=None
        instructions={'schema_guard_complete':True,'rationale_required':rationale,
                      'identity':identity if identity is not None else list(map(list,flow.identity))}
        (flow.folder/'question_instructions.json').write_text(json.dumps(instructions))
        return flow

    def test_only_bound_rationale_form_enables_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            for required,identity,expected in ((True,None,True),(False,None,False),
                (True,[['prompt','99999999'],['run','31435']],False)):
                flow=self.flow(tmp,required,identity)
                self.assertIs(flow.configure_rationale_short_listening(),expected)
                self.assertEqual(flow.background_listening,expected)
                if expected:self.assertEqual([a.player for a in flow.replay_driver.queue],['A','B'])

    def test_repeats_pairs_until_ready_then_stops_without_finishing_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            flow=self.flow(tmp);flow.configure_rationale_short_listening()
            backend=VirtualPlayers();backend.mouse.check_observation=lambda:False
            flow.mouse=backend.mouse;flow.load_source_replay_plan=Mock();flow.model_wait_motion=Mock()
            flow.analysis_process=Mock();flow.analysis_process.poll.return_value=None
            flow.rationale_listening_rng=random.Random(19)
            driver=ReplayDriver(backend,background_replays(flow.durations,rng=flow.rationale_listening_rng),
                lambda:backend.now,short_pause_rng=flow.rationale_listening_rng)
            driver.stop_fast=driver.stop;flow.replay_driver=driver
            flow.web_replays=True  # Exercise the legacy virtual webpage driver explicitly.
            with patch('conversation_form_prefetch.prepare',side_effect=AssertionError('must not scroll between short listens')):
                for _ in range(300):
                    flow.analysis_tick();backend.advance(.5)
                    if len(driver.completed)>=4:break
            self.assertEqual([a['player'] for a in driver.completed],['A','B','A','B'])
            self.assertTrue(all(2.99<=a['end']-a['start']<=7.01 for a in driver.completed))
            self.assertTrue(any(a['start']>0 for a in driver.completed))
            self.assertEqual(len({a['id'] for a in driver.completed}),4)
            flow.analysis_tick()  # Start the next A; completion can interrupt it.
            completed=len(driver.completed)
            flow.analysis_process.poll.return_value=0
            clicks=len(backend.clicks);flow.analysis_tick()
            self.assertEqual(len(backend.clicks),clicks)
            flow.analysis_process=None  # The model wait's finally block.
            flow.finish_replays(0)
            self.assertFalse(driver.pending)
            self.assertEqual(len(driver.completed),completed)
            self.assertTrue(all(not p['playing'] for p in backend.players.values()))

    def test_ready_during_before_press_never_starts_a_new_listen(self):
        with tempfile.TemporaryDirectory() as tmp:
            flow=self.flow(tmp);flow.configure_rationale_short_listening()
            backend=VirtualPlayers();backend.mouse.check_observation=lambda:False
            flow.mouse=backend.mouse;flow.load_source_replay_plan=Mock();flow.model_wait_motion=Mock()
            flow.analysis_process=Mock();flow.analysis_process.poll.return_value=None
            backend.guard_replay_action=flow.guard_replay_action
            original=backend.mouse.click_box
            def click(box,shape,before_press=None,**kwargs):
                flow.analysis_process.poll.return_value=0
                return original(box,shape,before_press=before_press,**kwargs)
            backend.mouse.click_box=click
            flow.replay_driver=ReplayDriver(backend,background_replays(flow.durations),lambda:backend.now)
            flow.web_replays=True
            flow.analysis_tick()
            self.assertEqual(backend.clicks,[])
            self.assertFalse(flow.replay_interrupted)

    def test_ready_guard_does_not_remove_manual_takeover_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            flow=self.flow(tmp);flow.configure_rationale_short_listening();flow.mouse=Mock()
            flow.analysis_process=Mock();flow.analysis_process.poll.return_value=0
            with self.assertRaises(AnalysisResultReady):flow.guard_replay_action()
            flow.analysis_process.poll.return_value=None;flow.replay_interrupted=True
            with self.assertRaisesRegex(RuntimeError,'人工接管'):flow.guard_replay_action()
