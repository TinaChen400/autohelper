import unittest
from unittest.mock import Mock,patch
import numpy as np
from conversation_auto import ConversationAuto,PlaybackOriginMissed,NativeReferenceReadUnavailable


class PlaybackRecoveryTests(unittest.TestCase):
    def test_nov24_b_autoplay_during_pointer_move_recovers_same_player(self):
        import json
        from pathlib import Path
        fixture=json.loads((Path(__file__).parent/'fixtures/nov24_b_autoplay_origin_failure.json').read_text(encoding='utf-8'))
        rows=fixture['readings']
        idle_row=next(r for r in rows if r['control']=='play b')
        late_row=next(r for r in rows if r['control']=='pause')
        self.assertGreater(late_row['current'],3)
        idle=dict(self.idle,timer=(idle_row['current'],idle_row['total']),control=idle_row['control'])
        late=dict(idle,timer=(late_row['current'],late_row['total']),control='pause')
        origin=dict(idle,timer=(1,idle_row['total']),control='pause')
        flow=self.flow
        flow.read_player=Mock(side_effect=[(self.image,p) for p in (idle,late,late,idle,idle,origin)])
        flow.find.return_value=(self.image,late)
        flow.reset_for_recording=Mock(return_value=(self.image,idle))
        flow.stop_capture=Mock();flow.start_capture=Mock();flow.wait_end=Mock()
        # This includes the actual production start checks, not a mocked
        # PlaybackOriginMissed: the recorded idle→late callback race must recover.
        observed=flow.start_with_origin_recovery(self.image,idle,idle_row['total'])
        self.assertEqual(observed,origin)
        flow.find.assert_called_once_with('B')
        flow.stop_capture.assert_called_once()
        flow.reset_for_recording.assert_called_once_with(self.image,late)
        flow.start_capture.assert_called_once_with('B',revision='origin_1')
        flow.wait_end.assert_not_called()
        self.assertEqual(flow.recording_press_origin['player'],'B')
        self.assertEqual(flow.recording_press_origin['current'],0)

    def test_dialogue_origin_recovery_is_bounded_and_preserves_other_player(self):
        flow=self.flow
        flow.start_recording_player=Mock(side_effect=PlaybackOriginMissed('late'))
        flow.stop_capture=Mock();flow.start_capture=Mock()
        flow.reset_for_recording=Mock(return_value=(self.image,self.idle))
        with self.assertRaises(PlaybackOriginMissed):
            flow.start_with_origin_recovery(self.image,self.idle,40)
        self.assertEqual(flow.start_recording_player.call_count,3)
        self.assertEqual(flow.start_capture.call_count,2)
        self.assertEqual([c.args[0] for c in flow.find.call_args_list],['B','B'])
        self.assertEqual([c.args[0] for c in flow.start_capture.call_args_list],['B','B'])

    def test_dialogue_recovery_never_restarts_unverified_origin(self):
        flow=self.flow
        flow.start_recording_player=Mock(side_effect=PlaybackOriginMissed('late'))
        flow.stop_capture=Mock();flow.start_capture=Mock()
        flow.reset_for_recording=Mock(return_value=(self.image,dict(self.idle,timer=(5,40))))
        with self.assertRaisesRegex(RuntimeError,'起点未核验'):
            flow.start_with_origin_recovery(self.image,self.idle,40)
        flow.start_capture.assert_not_called()

    def test_dialogue_recovery_rejects_changed_duration_before_reset(self):
        flow=self.flow
        flow.start_recording_player=Mock(side_effect=PlaybackOriginMissed('late'))
        flow.stop_capture=Mock();flow.start_capture=Mock();flow.reset_for_recording=Mock()
        flow.find.return_value=(self.image,dict(self.idle,timer=(5,41)))
        with self.assertRaisesRegex(RuntimeError,'时长变化'):
            flow.start_with_origin_recovery(self.image,self.idle,40)
        flow.start_capture.assert_not_called();flow.reset_for_recording.assert_not_called()

    def test_nonzero_paused_dialogue_origin_also_recovers(self):
        flow=self.flow
        late=dict(self.idle,timer=(5,40),control='resume')
        flow.read_player=Mock(side_effect=[(self.image,p) for p in (late,self.idle,self.idle,self.playing)])
        flow.find.return_value=(self.image,late)
        flow.stop_capture=Mock();flow.start_capture=Mock()
        flow.reset_for_recording=Mock(return_value=(self.image,self.idle))
        self.assertEqual(flow.start_with_origin_recovery(self.image,late,40),self.playing)
        flow.start_capture.assert_called_once_with('B',revision='origin_1')

    def press_flow(self):
        flow=self.flow
        if 'click_player' in flow.__dict__:del flow.click_player
        flow.hwnd=1;flow.mouse.expected=(500,940)
        flow.grab=Mock(return_value=(self.image.copy(),None))
        flow.park_player_pointer=Mock()
        return flow

    def test_pause_readback_pointer_clear_reaims_inside_verified_button(self):
        flow=self.press_flow();pressed=[]
        def move(point,shape,quick):flow.mouse.expected=tuple(point)
        flow.mouse.move.side_effect=move
        def click(box,shape,before_press,quick):
            flow.mouse.expected=(box[0]+box[2]/2,box[1]+box[3]/2)
            before_press()
            pressed.append(flow.mouse.expected)
        flow.mouse.click_box.side_effect=click
        def clear():flow.mouse.expected=(400,900)
        with patch('conversation_ocr.button_bounds',return_value=None):
            flow.click_player(self.image,self.idle,before_press=clear)
        x,y=pressed[0];bx,by,bw,bh=self.idle['button']
        self.assertTrue(bx<x<bx+bw and by<y<by+bh)
        flow.grab.assert_called_once_with(1)
        flow.mouse.move.assert_called_once()

    def test_pointer_clear_does_not_authorize_click_after_layout_change(self):
        from conversation_auto import ReplayInterference
        for box in (self.idle['header'],self.idle['button']):
            flow=self.press_flow()
            changed=self.image.copy();x,y,w,h=box;changed[y:y+h,x:x+w]=255
            flow.grab.return_value=(changed,None)
            def click(box,shape,before_press,quick):before_press()
            flow.mouse.click_box.side_effect=click
            def clear():flow.mouse.expected=(400,900)
            with patch('conversation_ocr.button_bounds',return_value=None):
                with self.assertRaises(ReplayInterference):
                    flow.click_player(self.image,self.idle,before_press=clear)
            flow.mouse.move.assert_not_called()

    def test_unchanged_pointer_does_not_add_screen_read_or_reposition(self):
        flow=self.press_flow()
        flow.mouse.click_box.side_effect=lambda box,shape,before_press,quick:before_press()
        with patch('conversation_ocr.button_bounds',return_value=None):
            flow.click_player(self.image,self.idle,before_press=lambda:None)
        flow.grab.assert_not_called();flow.mouse.move.assert_not_called()

    def test_native_reference_missing_icon_rebinds_and_restarts_clean_capture(self):
        flow=self.flow
        terminal=dict(self.idle,name='Reference1',timer=(21,21),control='play reference1')
        partial=dict(terminal,timer=(12,21),control='pause')
        origin=dict(partial,timer=(1,21))
        flow.start_recording_player=Mock(side_effect=[NativeReferenceReadUnavailable('native icon unreadable'),origin])
        flow.find.side_effect=[(self.image,partial),(self.image,terminal)]
        flow.stop_capture=Mock();flow.start_capture=Mock();flow.wait_end=Mock()
        with patch('conversation_reference.verify_reference_identity') as verify:
            self.assertEqual(flow.start_with_origin_recovery(self.image,terminal,21),origin)
        flow.stop_capture.assert_called_once()
        flow.wait_end.assert_called_once_with(partial)
        verify.assert_called_once_with(flow)
        flow.start_capture.assert_called_once_with('Reference1',revision='origin_1')

    def test_native_reference_unreadable_start_recovery_is_bounded(self):
        flow=self.flow
        terminal=dict(self.idle,name='Reference1',timer=(21,21),control='play reference1')
        flow.start_recording_player=Mock(side_effect=NativeReferenceReadUnavailable('native icon unreadable'))
        flow.find.return_value=(self.image,terminal)
        flow.stop_capture=Mock();flow.start_capture=Mock()
        with patch('conversation_reference.verify_reference_identity'):
            with self.assertRaises(NativeReferenceReadUnavailable):
                flow.start_with_origin_recovery(self.image,terminal,21)
        self.assertEqual(flow.start_recording_player.call_count,3)
        self.assertEqual(flow.start_capture.call_count,2)

    def setUp(self):
        self.image=np.zeros((1050,1800,3),dtype=np.uint8)
        self.idle=dict(name='B',button=(462,935,56,19),header=(451,847,115,22),timer=(0,40),control='resume')
        self.playing=dict(self.idle,control='pause',timer=(1,40))
        self.flow=ConversationAuto.__new__(ConversationAuto)
        self.flow.mouse=Mock();self.flow.status=Mock();self.flow.capture=None
        self.flow.find=Mock(return_value=(self.image,self.idle))
        self.flow.click_player=Mock(side_effect=lambda image,player,before_press:before_press())

    def test_footer_control_is_scrolled_before_returning(self):
        flow=self.flow
        del flow.find
        safe=dict(self.idle,button=(462,600,56,19))
        flow.observe=Mock(side_effect=[(self.image,[],{'B':self.idle}),(self.image,[],{'B':safe})])
        flow.scroll_page=Mock()
        self.assertEqual(flow.find('B')[1],safe)
        flow.scroll_page.assert_called_once()

    def test_idle_failure_relocates_and_retries(self):
        flow=self.flow
        flow.capture=object();flow.stop_capture=Mock();flow.start_capture=Mock()
        flow.read_player=Mock(side_effect=[(self.image,self.idle)]*16+[(self.image,self.playing)])
        self.assertEqual(flow.start_recording_player(self.image,self.idle,40)['control'],'pause')
        self.assertEqual(flow.click_player.call_count,2)
        flow.find.assert_called_once_with('B')
        flow.stop_capture.assert_called_once()
        flow.start_capture.assert_called_once_with('B',revision=2)

    def test_playback_starting_during_mouse_move_is_not_toggled(self):
        flow=self.flow
        flow.read_player=Mock(side_effect=[(self.image,self.idle),(self.image,self.playing),(self.image,self.playing)])
        self.assertEqual(flow.start_recording_player(self.image,self.idle,40),self.playing)
        flow.find.assert_not_called()

    def test_native_reference_is_verified_before_pointer_can_hide_icon(self):
        flow=self.flow
        del flow.click_player
        idle=dict(self.idle,name='Reference1',button=(547,236,6,7),
                  control='play reference1',timer=(24,24))
        playing=dict(idle,control='pause',timer=(1,24))
        hovered=False
        started=False

        def read(anchor):
            self.assertFalse(hovered,'the forwarded pointer hides the native icon')
            return self.image,playing if started else idle

        def click(box,shape,*,quick):
            nonlocal hovered,started
            self.assertEqual(box,idle['button'])
            self.assertTrue(quick)
            hovered=started=True

        def park(*args,**kwargs):
            nonlocal hovered
            hovered=False

        flow.read_player=Mock(side_effect=read)
        flow.mouse.click_box.side_effect=click
        flow.mouse.move.side_effect=park
        self.assertEqual(flow.start_recording_player(self.image,idle,24),playing)
        flow.mouse.click_box.assert_called_once()
        self.assertEqual(flow.read_player.call_count,3)

    def test_persistent_failure_has_bounded_retries(self):
        flow=self.flow;flow.read_player=Mock(return_value=(self.image,self.idle))
        with self.assertRaisesRegex(RuntimeError,'重试两次'):
            flow.start_recording_player(self.image,self.idle,40)
        self.assertEqual(flow.click_player.call_count,3)

    def test_late_playback_is_never_accepted_as_complete_recording(self):
        flow=self.flow
        flow.read_player=Mock(return_value=(self.image,dict(self.playing,timer=(5,40))))
        with self.assertRaisesRegex(RuntimeError,'错过零点'):
            flow.start_recording_player(self.image,self.idle,40)
        flow.click_player.assert_not_called()

    def test_reference_late_start_preserves_capture_and_retries_after_verified_end(self):
        flow=self.flow
        terminal=dict(self.idle,name='Reference1',timer=(15,15),control='play reference1')
        late=dict(terminal,timer=(8,15),control='pause')
        origin=dict(late,timer=(1,15))
        flow.start_recording_player=Mock(side_effect=[PlaybackOriginMissed(),origin])
        flow.find.side_effect=[(self.image,late),(self.image,terminal)]
        flow.stop_capture=Mock();flow.start_capture=Mock();flow.wait_end=Mock()
        with patch('conversation_reference.verify_reference_identity') as verify:
            self.assertEqual(flow.start_with_origin_recovery(self.image,terminal,15),origin)
        flow.stop_capture.assert_called_once()
        flow.wait_end.assert_called_once_with(late)
        verify.assert_called_once_with(flow)
        flow.start_capture.assert_called_once_with('Reference1',revision='origin_1')
        flow.start_recording_player.assert_called_with(self.image,terminal,15,retry_prefix='origin_1')

    def test_reference_recovery_does_not_start_when_terminal_state_is_unverified(self):
        flow=self.flow
        paused=dict(self.idle,name='Reference1',timer=(8,15),control='play reference1')
        flow.start_recording_player=Mock(side_effect=PlaybackOriginMissed())
        flow.find.return_value=(self.image,paused)
        flow.stop_capture=Mock();flow.start_capture=Mock()
        with patch('conversation_reference.verify_reference_identity'):
            with self.assertRaisesRegex(RuntimeError,'旧播放尚未确认结束'):
                flow.start_with_origin_recovery(self.image,paused,15)
        flow.start_capture.assert_not_called()
