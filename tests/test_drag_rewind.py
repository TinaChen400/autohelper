"""Archived native geometry with virtual state/input, never desktop actions."""
import json,random,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2
from conversation_drag_rewind import rewind
from player_timeline_state import progress_marker
from human_mouse import HumanMouse,Cancelled

FIX=Path(__file__).parent/'fixtures/dec03_drag_rewind'


class DragRewindTests(unittest.TestCase):
    def flow(self):
        image=cv2.imread(str(FIX/'page.png'))
        saved=json.loads((FIX/'observation.json').read_text(encoding='utf-8'))
        player=saved['players']['A'];player['timer']=tuple(player['timer'])
        zero={**player,'timer':(0,player['timer'][1])}
        f=SimpleNamespace(identity=saved['identity'],same_identity_pixels=Mock(return_value=True),
                          mouse=Mock(),status=Mock(),note_player_action=Mock())
        f.read_player=Mock(side_effect=[(image,player),(image,zero),(image,zero)])
        f.mouse.drag_box.side_effect=lambda a,b,s,before_press:before_press()
        return f,image,player

    def test_archived_visible_playhead_authorizes_one_drag_and_two_zero_reads(self):
        f,image,player=self.flow();marker=progress_marker(image,player)
        self.assertIsNotNone(marker)
        result=rewind(f,image,player,85)
        self.assertEqual(result[1]['timer'],(0,85))
        f.mouse.drag_box.assert_called_once()
        start,end,shape=f.mouse.drag_box.call_args.args
        fraction,(x,y,w,h)=marker
        self.assertLess(abs(start[0]+1-x-fraction*w),2)
        self.assertLessEqual(end[0]-x,2)
        f.note_player_action.assert_called_once_with('A')
        self.assertEqual(f.read_player.call_count,3)

    def test_missing_marker_or_changed_question_never_guesses_a_drag(self):
        f,image,player=self.flow();f.same_identity_pixels.return_value=False
        self.assertIsNone(rewind(f,image,player,85));f.mouse.drag_box.assert_not_called()
        f.same_identity_pixels.return_value=True
        with patch('player_timeline_state.progress_marker',return_value=None):
            self.assertIsNone(rewind(f,image,player,85))
        f.mouse.drag_box.assert_not_called()

    def test_new_timer_before_press_aborts_without_claiming_an_action(self):
        f,image,player=self.flow()
        f.read_player.side_effect=None;f.read_player.return_value=(image,{**player,'timer':(39,85)})
        with self.assertRaisesRegex(RuntimeError,'拖动归零前'):rewind(f,image,player,85)
        f.note_player_action.assert_not_called()

    def test_late_zero_acknowledgement_does_not_start_another_full_playback(self):
        f,image,player=self.flow();player={**player,'timer':(0,85)}
        bar=progress_marker(image,player)[1]
        f.read_player.side_effect=None;f.read_player.return_value=(image,player)
        with patch('player_timeline_state.progress_marker',return_value=(0.,bar)):
            self.assertEqual(rewind(f,image,player,85)[1]['timer'],(0,85))
        f.mouse.drag_box.assert_not_called()


class OwnedDragTests(unittest.TestCase):
    def mouse(self):
        m=HumanMouse.__new__(HumanMouse);m.rng=random.Random(42);m.hwnd=5
        m.check=Mock(return_value=False);m.check_context=Mock();m.event=Mock()
        m.event.wait.return_value=False;m.screen_point=lambda p,s:tuple(map(round,p))
        cursor=[(10,10)]
        def move(p,s,quick=False):m.expected=tuple(map(round,p));cursor[0]=m.expected
        m.move=move;m.position=lambda:cursor[0]
        api=Mock();api.GetAncestor.return_value=5;api.WindowFromPoint.return_value=5
        api.GetAsyncKeyState.return_value=0
        def set_pos(x,y):cursor[0]=(x,y);return True
        api.SetCursorPos.side_effect=set_pos
        return m,api

    def test_owned_press_is_released_after_normal_drag(self):
        m,api=self.mouse()
        with patch('human_mouse.u',api):m.drag_box((10,10,3,3),(30,10,3,3),(100,100,3))
        self.assertEqual([c.args[0] for c in api.mouse_event.call_args_list],[2,4])
        self.assertFalse(m.action_motion_active)

    def test_focus_loss_or_manual_pointer_change_releases_owned_press(self):
        for failure in ('focus','pointer','stop'):
            with self.subTest(failure=failure):
                m,api=self.mouse()
                if failure=='focus':m.check_context.side_effect=Cancelled('focus changed')
                elif failure=='pointer':m.position=lambda:(99,99)
                else:m.event.wait.return_value=True
                with patch('human_mouse.u',api),self.assertRaises(Cancelled):
                    m.drag_box((10,10,3,3),(30,10,3,3),(100,100,3))
                self.assertEqual([c.args[0] for c in api.mouse_event.call_args_list],[2,4])

    def test_takeover_after_prepress_check_never_sends_mouse_down(self):
        m,api=self.mouse();m.check.side_effect=[False,True]
        with patch('human_mouse.u',api),self.assertRaises(Cancelled):
            m.drag_box((10,10,3,3),(30,10,3,3),(100,100,3),before_press=Mock())
        api.mouse_event.assert_not_called()
