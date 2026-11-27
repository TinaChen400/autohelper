from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from conversation_auto import ConversationAuto, ReplayInterference


class PhaseHandoverTests(unittest.TestCase):
    def test_optional_background_listening_never_waits_after_model_completes(self):
        flow=object.__new__(ConversationAuto)
        flow.background_listening=True;flow.mouse=SimpleNamespace(context_wait_seconds=None)
        flow.replay_interrupted=True
        flow.replay_driver=SimpleNamespace(queue=[object()],active=object(),stop=Mock(),progress=Mock())
        flow.status=Mock()
        flow.finish_replays(0)
        self.assertEqual(flow.replay_driver.queue,[])
        self.assertIsNone(flow.replay_driver.active)
        flow.replay_driver.stop.assert_not_called()
        self.assertIsNone(flow.mouse.context_wait_seconds)

    def test_background_prefetch_mouse_wait_failure_does_not_kill_model_wait(self):
        flow=object.__new__(ConversationAuto)
        flow.background_listening=True;flow.mouse=SimpleNamespace(context_wait_seconds=None)
        flow.replay_interrupted=False;flow.replay_driver=SimpleNamespace(pending=False)
        flow.load_judgment_replay_plan=Mock();flow.model_wait_motion=Mock()
        flow._analysis_tick=Mock(side_effect=RuntimeError('mouse busy'));flow.status=Mock()
        flow.event=Mock();flow.event.is_set.return_value=False
        with patch('conversation_form_prefetch.prepare',side_effect=RuntimeError('mouse busy')):
            flow.analysis_tick()
        flow._analysis_tick.assert_not_called()
        self.assertIsNone(flow.mouse.context_wait_seconds)

    def test_default_review_does_not_schedule_extra_webpage_playback(self):
        flow=object.__new__(ConversationAuto)
        flow.web_replays=False
        # No filesystem paths or driver are needed when extra playback is off.
        flow.load_source_replay_plan()
        flow.load_judgment_replay_plan()
        flow.mouse=Mock()
        flow.analysis_tick()
        flow.mouse.check_observation.assert_not_called()
        flow.mouse.check.assert_not_called()

    def flow(self):
        flow=object.__new__(ConversationAuto)
        flow.load_source_replay_plan=Mock();flow.load_judgment_replay_plan=Mock()
        flow.replay_interrupted=False;flow.replay_revision=None
        flow.replay_driver=SimpleNamespace(active=None)
        flow.mouse=Mock();flow.mouse.check_observation.return_value=True
        flow.verify_replay_identity=Mock();flow.status=Mock()
        return flow

    def test_recording_phase_pointer_movement_requires_fresh_identity_not_cancellation(self):
        flow=self.flow();flow.analysis_tick()
        flow.verify_replay_identity.assert_called_once()
        self.assertFalse(flow.replay_interrupted)

    def test_interference_requires_idle_and_identity_before_replaying_interval(self):
        flow=self.flow();flow.replay_revision=2
        action=object()
        flow.replay_driver=SimpleNamespace(active={'phase':'playing','action':action},queue=[],progress=Mock())
        flow.analysis_tick()
        self.assertFalse(flow.replay_interrupted)
        flow.mouse.check.assert_called_once()
        flow.verify_replay_identity.assert_called_once()
        self.assertIsNone(flow.replay_driver.active)
        self.assertEqual(flow.replay_driver.queue,[action])

    def test_changed_identity_never_restores_interrupted_interval(self):
        flow=self.flow();flow.replay_revision=2
        flow.replay_driver=SimpleNamespace(active={'phase':'playing','action':object()},queue=[],progress=Mock())
        flow.verify_replay_identity.side_effect=RuntimeError('different question')
        with self.assertRaises(RuntimeError):flow.analysis_tick()
        self.assertEqual(flow.replay_driver.queue,[])

    def test_manual_input_inside_replay_click_rebinds_instead_of_stopping(self):
        flow=self.flow();flow.replay_revision=2
        flow.mouse.check_observation.return_value=False
        action=object()
        flow.replay_driver=SimpleNamespace(active={'phase':'playing','action':action},
            queue=[],pending=True,progress=Mock(),tick=Mock(side_effect=ReplayInterference('manual')))
        flow.analysis_tick()
        self.assertFalse(flow.replay_interrupted)
        flow.verify_replay_identity.assert_called_once()
        self.assertEqual(flow.replay_driver.queue,[action])
        self.assertIsNone(flow.replay_driver.active)

    def test_interrupted_begin_preserves_pending_interval(self):
        from conversation_replay import ReplayDriver
        action=SimpleNamespace(id='A_long')
        flow=SimpleNamespace(event=Mock())
        flow.event.is_set.return_value=False
        driver=ReplayDriver(flow,[action])
        driver.begin=Mock(side_effect=ReplayInterference('manual'))
        with self.assertRaises(ReplayInterference):driver.tick()
        self.assertEqual(driver.queue,[action])
        self.assertIsNone(driver.active)
