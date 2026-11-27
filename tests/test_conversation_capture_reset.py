import unittest
from unittest.mock import Mock, patch
import numpy as np
from conversation_auto import ConversationAuto


class CaptureResetTests(unittest.TestCase):
    def test_reference_search_returns_to_top_even_when_a_is_visible(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock()
        image=np.zeros((100,100,3),np.uint8)
        reference={'name':'Reference1','button':(10,40,30,15)}
        flow.observe=Mock(side_effect=[(image,[],{'A':{}}),(image,[],{'Reference1':reference})])
        flow.scroll_page=Mock();flow.top=Mock()
        self.assertEqual(flow.find('Reference1')[1],reference)
        flow.scroll_page.assert_called_once_with(image,down=False,notches=24)
        flow.top.assert_not_called()

    def test_autoplay_race_before_seek_reobserves_then_retries(self):
        flow,image=self.flow([self.player(1,'pause'),self.player(1,'resume'),self.player(1,'resume'),
                              self.player(0,'resume'),self.player(0,'resume')])
        flow.find=Mock(return_value=(image,self.player(1,'resume')))
        flow.status=Mock()
        with patch('conversation_listening.timeline_box',return_value=(10,40,300,20)):
            _,player=flow.reset_for_recording(image,self.player(1,'resume'))
        self.assertEqual(player['timer'],(0,76))
        flow.find.assert_not_called()
        self.assertEqual(flow.mouse.click_box.call_count,2)

    def test_other_player_is_verified_paused_before_isolated_capture(self):
        from tests.conversation_replay_fake import VirtualPlayers
        flow=VirtualPlayers()
        flow.players['B'].update(position=7,playing=True)
        ConversationAuto.pause_other_player(flow,'A')
        self.assertFalse(flow.players['B']['playing'])
        self.assertEqual([r['action'] for r in flow.clicks],['pause'])

    def test_pause_rebound_layout_is_used_for_seek_checks(self):
        original=self.player()
        moved={**self.player(control='resume'),'header':(10,40,100,20),
               'button':(10,110,50,20)}
        flow,image=self.flow([moved,self.player(0,'resume'),self.player(0,'resume')])
        with patch('conversation_replay.ReplayDriver.pause',return_value=moved), \
             patch('conversation_replay.ReplayDriver.__init__',return_value=None), \
             patch('conversation_replay.ReplayDriver.last_pause_image',image,create=True), \
             patch('conversation_listening.timeline_box',return_value=(10,70,300,20)):
            flow.reset_for_recording(image,original)
        self.assertEqual(flow.read_player.call_args_list[0].args[0]['header'],moved['header'])

    def test_other_player_ending_before_press_is_not_restarted(self):
        from tests.conversation_replay_fake import VirtualPlayers
        flow=VirtualPlayers()
        flow.players['B'].update(position=26.9,playing=True)
        ConversationAuto.pause_other_player(flow,'A')
        self.assertFalse(flow.players['B']['playing'])
        self.assertEqual(flow.clicks,[])

    def player(self, current=12, control='pause'):
        return {'name':'B','timer':(current,76),'control':control,
                'header':(10,10,100,20),'button':(10,80,50,20)}

    def flow(self, readings):
        image=np.zeros((200,400,3),np.uint8)
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.mouse=Mock()
        flow.read_player=Mock(side_effect=[(image,p) for p in readings])
        flow.click_player=Mock(side_effect=lambda image,player,before_press:before_press())
        flow.mouse.click_box.side_effect=lambda box,shape,before_press:before_press()
        return flow,image

    def test_running_autoplay_pauses_and_rewinds_without_waiting_for_end(self):
        flow,image=self.flow([self.player(),self.player(control='resume'),
            self.player(control='resume'),self.player(0,'resume'),self.player(0,'resume')])
        with patch('conversation_listening.timeline_box',return_value=(10,40,300,20)):
            _,player=flow.reset_for_recording(image,self.player())
        self.assertEqual(player['timer'],(0,76))
        flow.click_player.assert_called_once()
        flow.mouse.click_box.assert_called_once()

    def test_already_paused_player_does_not_resume_before_rewind(self):
        flow,image=self.flow([self.player(control='resume'),self.player(0,'resume'),self.player(0,'resume')])
        with patch('conversation_listening.timeline_box',return_value=(10,40,300,20)):
            flow.reset_for_recording(image,self.player(control='resume'))
        flow.click_player.assert_not_called()
        flow.mouse.click_box.assert_called_once()

    def test_unresponsive_pause_waits_for_verified_end_then_continues(self):
        flow,image=self.flow([])
        flow.status=Mock();flow.wait_end=Mock()
        readings=iter([self.player() for _ in range(36)]+[self.player(76,'play b')])
        flow.read_player=Mock(side_effect=lambda anchor:(image,next(readings)))
        ended_image,ended=flow.pause_for_recording(self.player(),check_replay_context=False)
        self.assertEqual(ended['timer'],(76,76))
        self.assertEqual(flow.click_player.call_count,2)
        flow.wait_end.assert_called_once()
        flow.mouse.click_box.assert_not_called()

    def test_unresponsive_pause_cannot_continue_without_verified_end(self):
        from conversation_replay import PlaybackPauseUnresponsive
        flow,image=self.flow([]);flow.status=Mock();flow.wait_end=Mock()
        flow.read_player=Mock(return_value=(image,self.player()))
        with patch('conversation_replay.ReplayDriver.pause',side_effect=PlaybackPauseUnresponsive()):
            with self.assertRaisesRegex(RuntimeError,'结束尚未核验'):
                flow.pause_for_recording(self.player())
        flow.mouse.click_box.assert_not_called()

    def test_unrelated_pause_failure_is_not_swallowed(self):
        flow,image=self.flow([]);flow.wait_end=Mock()
        with patch('conversation_replay.ReplayDriver.pause',side_effect=RuntimeError('identity changed')):
            with self.assertRaisesRegex(RuntimeError,'identity changed'):
                flow.pause_for_recording(self.player())
        flow.wait_end.assert_not_called()

    def test_missing_waveform_never_guesses_a_seek(self):
        flow,image=self.flow([])
        with patch('conversation_listening.timeline_box',return_value=None):
            with self.assertRaisesRegex(RuntimeError,'波形条'):
                flow.reset_for_recording(image,self.player(control='resume'))
        flow.mouse.click_box.assert_not_called()

    def test_unresponsive_seek_finishes_old_playback_and_returns_safe_end(self):
        flow,image=self.flow([self.player(control='resume')]+[self.player(1,'resume') for _ in range(13)])
        flow.status=Mock();flow.wait_end=Mock()
        flow.find=Mock(side_effect=[(image,self.player(1,'resume')),(image,self.player(76,'play b'))])
        with patch('conversation_listening.timeline_box',return_value=(10,40,300,20)):
            _,player=flow.reset_for_recording(image,self.player(control='resume'))
        self.assertEqual(player['timer'],(76,76))
        flow.wait_end.assert_called_once()
        flow.mouse.click_box.assert_called_once()


if __name__=='__main__':unittest.main()
