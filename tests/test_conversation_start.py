import unittest
import numpy as np
from conversation_auto import ConversationAuto,confirmed_playback_start,start_listening_button,player_rows
from unittest.mock import Mock

def text(label,x,y,w=100,h=20,score=.99):
    return (np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]]),label,score)
class StartTests(unittest.TestCase):
    def test_fresh_heard_full_flag_survives_a_partial_replay_position(self):
        lines=[text('Conversation A',100,200,125,24),text('Resume',110,290,50),
               text('0:10 / 1:35',170,290),text('Heard in full',700,200)]
        player=player_rows(lines)['A']
        self.assertTrue(player['heard_full'])
        self.assertEqual(player['timer'],(10,95))
        lines[-1]=text('Heard 10%',700,200)
        self.assertFalse(player_rows(lines)['A']['heard_full'])
    def players(self,control='play a',elapsed=0):
        return {'A':{'header':(100,200,125,24),'button':(110,290,45,20),'control':control,'timer':(elapsed,95)}}
    def test_initial_gate(self):
        self.assertEqual(start_listening_button([text('Start listening',200,130)],self.players()),(200,130,100,20))
    def test_ocr_play_a_without_space_allows_initial_gate(self):
        lines=[text('Start listening',200,130),text('Conversation A',100,200,125,24),
               text('PlayA',110,290,50),text('0:00 / 1:08',170,290)]
        self.assertEqual(start_listening_button(lines,player_rows(lines)),(200,130,100,20))
    def test_no_gate_after_start(self):
        self.assertIsNone(start_listening_button([],self.players('pause',2)))
    def test_ambiguous_gate_rejected(self):
        with self.assertRaises(RuntimeError):start_listening_button([text('Start listening',200,130)]*2,self.players())
    def test_running_or_missing_player_rejected(self):
        for players in ({},self.players('pause',2)):
            with self.assertRaises(RuntimeError):start_listening_button([text('Start listening',200,130)],players)
    def test_instructions_are_not_button(self):
        self.assertIsNone(start_listening_button([text('Press Start listening: Conversation A plays',200,130)],self.players()))
    def test_all_player_controls(self):
        for side in ('A','B'):
            for label,expected in [('Play '+side,'play '+side.lower()),('Pause','pause'),('Payse','pause'),('Resume','resume')]:
                lines=[text('Conversation '+side,100,200,125,24),text(label,110,290,50),text('0:02 / 1:35',170,290)]
                self.assertEqual(player_rows(lines)[side]['control'],expected)
    def test_generic_play_is_owned_by_its_conversation_heading(self):
        for side in ('A','B'):
            for label in ('Play','Replay'):
                lines=[text('Conversation '+side,100,200,125,24),
                       text(label,110,290,50),text('0:00 / 1:35',170,290)]
                self.assertEqual(player_rows(lines)[side]['control'],'play '+side.lower())

    def test_two_generic_controls_keep_separate_player_ownership(self):
        lines=[]
        for side,y,total in (('A',100,'0:57'),('B',400,'0:50')):
            lines.extend([text('Conversation '+side,100,y,125,24),
                          text('Play',110,y+90,50),text('0:00 / '+total,170,y+90)])
        players=player_rows(lines)
        self.assertEqual(players['A']['timer'],(0,57))
        self.assertEqual(players['B']['timer'],(0,50))

    def test_generic_play_without_heading_is_not_bound_by_guess(self):
        self.assertEqual(player_rows([text('Play',110,290,50),text('0:00 / 1:35',170,290)]),{})
class PlaybackStartTests(unittest.TestCase):
    def test_zero_digits_without_pause_are_not_playing(self):
        for control in ('play a','play b','resume'):
            self.assertFalse(confirmed_playback_start({'timer':(0,95),'control':control},95))
    def test_playing_requires_origin_and_same_duration(self):
        self.assertTrue(confirmed_playback_start({'timer':(2,95),'control':'pause'},95))
        self.assertFalse(confirmed_playback_start({'timer':(5,95),'control':'pause'},95))
        self.assertFalse(confirmed_playback_start({'timer':(0,99),'control':'pause'},95))

class StartTransitionTests(unittest.TestCase):
    def test_native_gate_rebinds_once_and_uses_already_observed_progress(self):
        flow=self.flow([self.frame(),self.frame(False,2,'pause')])
        flow.fast_start_poll=True;flow.charge_player_supplement=Mock();flow.bind_identity_pixels=Mock()
        flow.read_player=Mock(side_effect=AssertionError('No duplicate player recognition after a proved snapshot'))
        flow.ensure_listening_started()
        flow.mouse.click_box.assert_called_once()
        flow.charge_player_supplement.assert_called_once_with('A','start_listening_layout_transition')
        flow.read_player.assert_not_called()

    def test_native_short_clip_can_finish_during_the_single_rebind(self):
        before=self.frame();before[2]['A']['timer']=(0,18)
        done=self.frame(False,18,'play a');done[2]['A'].update(timer=(18,18),heard_full=True)
        flow=self.flow([before,done]);flow.fast_start_poll=True
        flow.charge_player_supplement=Mock();flow.bind_identity_pixels=Mock();flow.read_player=Mock()
        flow.ensure_listening_started();flow.read_player.assert_not_called()

    def test_short_clip_completed_before_confirmation_still_confirms_gate(self):
        done=self.frame(False,95,'play a');done[2]['A']['heard_full']=True
        flow=self.flow([self.frame(),self.frame(),done])
        flow.ensure_listening_started()
        flow.mouse.click_box.assert_called_once()

    def test_punctuated_header_is_rechecked_instead_of_blocking_valid_start(self):
        second=self.frame(prompt='13.471385')
        flow=self.flow([second,self.frame(False,1,'pause')])
        flow.detector=Mock();flow.detector.read_question_marker.return_value=flow.identity
        flow.ensure_listening_started()
        flow.detector.read_question_marker.assert_called_once_with(second[0],fresh=True)
        flow.mouse.click_box.assert_called_once()

    def test_dedicated_reader_changed_question_still_blocks_click(self):
        flow=self.flow([self.frame(prompt='13.471385')])
        flow.detector=Mock();flow.detector.read_question_marker.return_value=(('prompt','99999999'),('run','27117'))
        with self.assertRaisesRegex(RuntimeError,'本题绑定'):flow.ensure_listening_started()
        flow.mouse.click_box.assert_not_called()

    def frame(self,gate=True,elapsed=0,control='play a',prompt='13471385'):
        lines=[text('Prompt #'+prompt+' Run #27117',10,30)]
        if gate:lines.append(text('Start listening',200,130))
        player={'name':'A','header':(100,200,125,24),'button':(110,290,50,20),
                'control':control,'timer':(elapsed,95)}
        return np.zeros((850,1453,3),dtype=np.uint8),lines,{'A':player}
    def flow(self,frames):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.identity=(('prompt','13471385'),('run','27117'))
        flow.mouse=Mock();flow.status=Mock();flow.observe=Mock(side_effect=frames)
        flow.grab=Mock(return_value=(frames[0][0],None));flow.hwnd=1
        flow.actual_clicks=[]
        def click(box,shape,before_press=None,quick=False):
            if before_press:before_press()
            flow.actual_clicks.append(box)
        flow.mouse.click_box.side_effect=click
        return flow
    def test_click_once_and_confirm_progress(self):
        flow=self.flow([self.frame(),self.frame(),self.frame(False,0,'pause'),self.frame(False,1,'pause')])
        flow.ensure_listening_started()
        flow.mouse.click_box.assert_called_once()
        self.assertTrue(flow.mouse.click_box.call_args.kwargs['quick'])
        # This black fixture has no verified clear patch. Starting playback
        # must not force an arbitrary detour to the far-right gutter.
        flow.mouse.move.assert_not_called()
        self.assertIn('计时已推进',flow.status.call_args.args[0])
    def test_already_playing_is_not_clicked(self):
        flow=self.flow([self.frame(False,12,'pause')]);flow.ensure_listening_started()
        flow.mouse.click_box.assert_not_called()
    def test_delayed_gate_disappearance_does_not_reject_playback_transition(self):
        flow=self.flow([self.frame(),self.frame(),self.frame(True,1,'pause'),self.frame(False,2,'pause')])
        flow.ensure_listening_started()
        flow.mouse.click_box.assert_called_once()
    def test_changed_duration_after_click_is_rejected_without_second_click(self):
        changed=self.frame(False,1,'pause');changed[2]['A']['timer']=(1,99)
        flow=self.flow([self.frame(),self.frame(),changed])
        with self.assertRaisesRegex(RuntimeError,'时长变化'):flow.ensure_listening_started()
        flow.mouse.click_box.assert_called_once()
    def test_missing_identity_after_click_cannot_confirm_start(self):
        missing=self.frame(False,1,'pause');missing[1].clear()
        flow=self.flow([self.frame(),self.frame()]+[missing]*8)
        with self.assertRaisesRegex(RuntimeError,'未确认播放推进'):flow.ensure_listening_started()
        flow.mouse.click_box.assert_called_once()
    def test_no_response_does_not_repeatedly_click(self):
        flow=self.flow([self.frame() for _ in range(10)])
        with self.assertRaisesRegex(RuntimeError,'未确认播放推进'):flow.ensure_listening_started()
        flow.mouse.click_box.assert_called_once()
    def test_new_question_before_click_is_rejected(self):
        flow=self.flow([self.frame(prompt='99999999')])
        with self.assertRaises(RuntimeError):flow.ensure_listening_started()
        flow.mouse.click_box.assert_not_called()
    def test_actual_button_movement_is_reobserved_once_before_click(self):
        second=self.frame();second[1][-1]=text('Start listening',240,130)
        second[0][130:150,200:340]=255
        flow=self.flow([self.frame(),second,self.frame(False,1,'pause')])
        flow.grab.return_value=(second[0],None)
        flow.ensure_listening_started()
        self.assertEqual(len(flow.actual_clicks),1)
        self.assertEqual(flow.actual_clicks[0][0],240)

if __name__=='__main__':unittest.main()
