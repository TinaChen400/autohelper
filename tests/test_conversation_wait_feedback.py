import unittest
from unittest.mock import Mock, patch
from human_mouse import HumanMouse
from conversation_auto import ConversationAuto

class WaitFeedbackTests(unittest.TestCase):
    def test_confirmed_start_clock_precedes_first_wait_poll(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock();clock=[100.]
        samples=iter([(1,103.),(5,104.16),(12,111.2)])
        def read(anchor):
            second,stamp=next(samples);clock[0]=stamp
            return None,{'timer':(second,12),'control':'pause' if second<12 else 'play reference1'}
        flow.read_player=read
        with patch('conversation_auto.time.monotonic',side_effect=lambda:clock[0]):
            result=flow.wait_end({'timer':(0,12)},recording=True,origin_confirmed=True,
                origin_reading={'current':0,'monotonic':100.})
        self.assertEqual(result[-1]['current'],12)

    def test_real_seek_is_rejected_even_with_confirmed_start_clock(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock()
        flow.read_player=Mock(return_value=(None,{'timer':(12,12),'control':'play reference1'}))
        with patch('conversation_auto.time.monotonic',return_value=104.):
            with self.assertRaisesRegex(RuntimeError,'异常跳跃'):
                flow.wait_end({'timer':(0,12)},recording=True,origin_confirmed=True,
                    origin_reading={'current':0,'monotonic':100.})

    def test_remote_stale_frame_catches_up_with_elapsed_wall_time(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock()
        clock=[100.0]
        def read(anchor):
            second,stamp=next(samples);clock[0]=stamp
            return None,{'timer':(second,7),'control':'pause'}
        samples=iter([(1,100),(2,101),(3,105),(7,106)])
        flow.read_player=read
        with patch('conversation_auto.time.monotonic',side_effect=lambda:clock[0]):
            result=flow.wait_end({'timer':(0,7)},recording=True,origin_confirmed=True)
        self.assertEqual(result[-1]['current'],7)

    def test_recording_pause_is_not_counted_as_continuous_audio(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock()
        flow.read_player=Mock(return_value=(None,{'timer':(2,10),'control':'resume'}))
        with self.assertRaisesRegex(RuntimeError,'中途播放已暂停'):
            flow.wait_end({'timer':(0,10)},recording=True,origin_confirmed=True)
    def test_impossible_timer_jump_is_rejected(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock()
        flow.read_player=Mock(side_effect=[(None,{'timer':(i,10),'control':'pause'}) for i in (0,10,10)])
        with patch('conversation_auto.time.monotonic',return_value=100):
            with self.assertRaisesRegex(RuntimeError,'异常跳跃'):
                flow.wait_end({'timer':(0,10)},recording=True,origin_confirmed=True)

    def test_single_bad_timer_read_is_excluded_after_fresh_confirmation(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock();clock=[100.]
        samples=iter([(42,142.),(48,142.5),(43,143.),(68,168.)])
        def read(anchor):
            second,stamp=next(samples);clock[0]=stamp
            return None,{'timer':(second,68),'control':'pause' if second<68 else 'play a'}
        flow.read_player=read
        with patch('conversation_auto.time.monotonic',side_effect=lambda:clock[0]):
            result=flow.wait_end({'timer':(0,68)},recording=True,origin_confirmed=True,
                                 origin_reading={'current':0,'monotonic':100.})
        self.assertEqual([row['current'] for row in result],[42,43,68])

    def test_unrecorded_native_loading_catchup_does_not_abort_clean_capture_setup(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock();clock=[100.]
        samples=iter([(2,100.),(5,101.11),(6,102.27),(7,103.41),(8,104.55),(10,105.63),(12,107.)])
        def read(anchor):
            second,stamp=next(samples);clock[0]=stamp
            return None,{'timer':(second,12),'control':'pause' if second<12 else 'play reference1'}
        flow.read_player=read
        with patch('conversation_auto.time.monotonic',side_effect=lambda:clock[0]):
            result=flow.wait_end({'timer':(0,12)})
        self.assertEqual(result[-1]['current'],12)
        flow.mouse.click_box.assert_not_called()
    def test_prior_confirmed_origin_survives_later_first_poll(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock()
        flow.read_player=Mock(side_effect=[(None,{'timer':(i,5),'control':'pause' if i<5 else 'resume'}) for i in (4,5)])
        with patch('conversation_auto.time.monotonic',return_value=100):
            result=flow.wait_end({'timer':(0,5)},recording=True,origin_confirmed=True)
        self.assertEqual(result[-1]['current'],5)
    def test_playback_observation_does_not_wait_for_mouse_ownership(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock()
        flow.mouse.wait.side_effect=AssertionError('Playback poll must not acquire input ownership')
        flow.read_player=Mock(side_effect=[(None,{'timer':(i,2),'control':'pause'}) for i in (0,1,2)])
        with patch('conversation_auto.time.monotonic',return_value=100):
            readings=flow.wait_end({'timer':(0,2)})
        self.assertEqual([row['current'] for row in readings],[0,1,2])
        self.assertEqual(flow.mouse.wait_observation.call_count,2)
        flow.mouse.wait.assert_not_called();flow.mouse.click_box.assert_not_called()
    def test_manual_wait_reports_focus_loss_and_resume(self):
        mouse=HumanMouse.__new__(HumanMouse)
        mouse.hwnd=1;mouse.geometry=(0,0,100,100);mouse.expected=(0,0)
        mouse.position=Mock(return_value=(10,0));mouse.check_context=Mock()
        mouse.escape_requested=Mock(return_value=False);mouse.on_pause=Mock()
        mouse.event=Mock();clock=[0.0]
        def wait(seconds):clock[0]+=.5;return False
        mouse.event.wait.side_effect=wait
        api=Mock();api.GetAncestor.side_effect=lambda hwnd,flag:hwnd
        api.GetForegroundWindow.side_effect=[1,2,2]+[1]*20
        api.GetAsyncKeyState.return_value=0
        with patch('human_mouse.u',api),patch('human_mouse.client',return_value=mouse.geometry), \
             patch('human_mouse.time.monotonic',side_effect=lambda:clock[0]), \
             patch('worker_watch.pulse') as pulse:
            self.assertTrue(mouse.check())
        messages=[call.args[0] for call in mouse.on_pause.call_args_list]
        self.assertTrue(any('等待向日葵焦点' in message for message in messages))
        self.assertTrue(any('已返回向日葵' in message for message in messages))
        self.assertIn('鼠标已停稳，继续核对当前画面。',messages)
        self.assertIn('focus_wait',[call.args[0] for call in pulse.call_args_list])
        self.assertIn('manual_input_wait',[call.args[0] for call in pulse.call_args_list])
        api.SetCursorPos.assert_not_called();api.mouse_event.assert_not_called()

    def test_conversation_wires_wait_messages_to_status(self):
        with patch('conversation_auto.ROOT') as root,patch('human_mouse.HumanMouse') as mouse:
            flow=ConversationAuto(1,Mock(),Mock(),Mock())
        self.assertEqual(mouse.return_value.on_pause,flow.status)

if __name__=='__main__':unittest.main()
