import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from v2_autoplay import wait_for_b

class AutoplayTests(unittest.TestCase):
    def flow(self,positions):
        return SimpleNamespace(identity=(('prompt','16453790'),('run','35387')),
            mouse=SimpleNamespace(check=Mock(),wait_observation=Mock(),interference_count=0),
            capture=SimpleNamespace(poll=lambda:None),log=Mock(),
            find_visible_player=Mock(side_effect=[(None,{'name':'B','timer':(p,49),'control':s}) for p,s in positions]))
    def test_delayed_autoplay_after_real_zero_preserves_origin_without_button_input(self):
        f=self.flow([(0,'play b'),(0,'play b'),(3,'pause')])
        with patch('v2_autoplay.time.monotonic',side_effect=[100,100,101,104]):b,origin=wait_for_b(f)
        self.assertEqual(b['timer'],(3,49));self.assertEqual(origin['current'],0)
        self.assertEqual(origin['monotonic'],100);self.assertFalse(f.log.call_args.kwargs['button_input_sent'])
    def test_already_running_without_observed_zero_does_not_invent_full_coverage(self):
        f=self.flow([(3,'pause')])
        with patch('v2_autoplay.time.monotonic',side_effect=[100,100]):_,origin=wait_for_b(f)
        self.assertEqual(origin['current'],3)
    def test_missing_autoplay_times_out_without_play_b_fallback(self):
        f=self.flow([(0,'play b'),(0,'play b')])
        with patch('v2_autoplay.time.monotonic',side_effect=[100,100,110]):
            with self.assertRaisesRegex(RuntimeError,'10秒未启动'):wait_for_b(f)
        self.assertFalse(f.log.call_args.kwargs['button_input_sent'])
    def test_manual_interference_or_dead_recorder_cannot_be_adopted(self):
        f=self.flow([(0,'play b')]);f.mouse.check.side_effect=lambda:setattr(f.mouse,'interference_count',1)
        with self.assertRaisesRegex(RuntimeError,'人工操作变化'):wait_for_b(f)
        f=self.flow([(0,'pause')]);f.capture.poll=lambda:1
        with self.assertRaisesRegex(RuntimeError,'录音未运行'):wait_for_b(f)
    def test_impossible_clock_jump_is_rejected(self):
        f=self.flow([(0,'play b'),(20,'pause')])
        with patch('v2_autoplay.time.monotonic',side_effect=[100,100,101]):
            with self.assertRaisesRegex(RuntimeError,'超过实际等待'):wait_for_b(f)
    def test_manual_change_during_player_read_cannot_publish_adoption(self):
        f=self.flow([(0,'pause')])
        def changed(*args,**kwargs):
            f.mouse.interference_count=1
            return None,{'name':'B','timer':(0,49),'control':'pause'}
        f.find_visible_player.side_effect=changed
        with self.assertRaisesRegex(RuntimeError,'人工操作变化'):wait_for_b(f)
        f.log.assert_not_called()
