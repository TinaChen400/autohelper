import unittest
from unittest.mock import Mock,patch
from conversation_auto import ConversationAuto,confirmed_from_press


class PlaybackClockTests(unittest.TestCase):
    def test_four_second_first_frame_is_valid_after_our_verified_press(self):
        player={'name':'A','timer':(4,74),'control':'pause'}
        origin={'player':'A','total':74,'monotonic':2316.843}
        self.assertTrue(confirmed_from_press(player,74,origin,2322.078))
        self.assertFalse(confirmed_from_press(player,74,None,2322.078))
        self.assertFalse(confirmed_from_press(player,74,origin,2317.))

    def flow(self,frames):
        flow=object.__new__(ConversationAuto)
        flow.mouse=Mock();flow.send=Mock()
        clock=[0.]
        observations=iter(frames)
        def read(anchor):
            clock[0],current=next(observations)
            return None,{'name':'A','timer':(current,86),'control':'pause'}
        flow.read_player=read
        return flow,clock

    def test_delayed_first_video_frame_uses_verified_press_clock(self):
        flow,clock=self.flow([(4.,1),(4.6,4),(69.7,69),(86.8,86)])
        with patch('conversation_auto.time.monotonic',side_effect=lambda:clock[0]):
            rows=flow.wait_end({'name':'A','timer':(0,86)},recording=True,
                origin_confirmed=True,origin_reading={'current':0,'monotonic':0.})
        self.assertEqual(rows[-1]['current'],86)

    def test_actual_forward_jump_remains_rejected(self):
        flow,clock=self.flow([(4.,1),(50.,69),(50.1,69)])
        with patch('conversation_auto.time.monotonic',side_effect=lambda:clock[0]):
            with self.assertRaisesRegex(RuntimeError,'异常跳跃'):
                flow.wait_end({'name':'A','timer':(0,86)},recording=True,
                    origin_confirmed=True,origin_reading={'current':0,'monotonic':0.})
