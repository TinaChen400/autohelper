import unittest
from unittest.mock import Mock, patch
from human_mouse import HumanMouse


class ManualResumeTests(unittest.TestCase):
    def test_chat_typing_finishes_before_focus_is_reacquired(self):
        mouse=object.__new__(HumanMouse)
        mouse.hwnd=123;mouse.position=Mock(return_value=(10,10));mouse.check_context=Mock();mouse.on_pause=Mock()
        mouse.reacquire_idle_seconds=1.2;clock=[0.];foreground=[456];activated=[]
        def activate():activated.append(clock[0]);foreground[0]=123
        mouse.reacquire_focus=activate;mouse.event=Mock()
        mouse.event.wait.side_effect=lambda seconds:clock.__setitem__(0,clock[0]+.1) or False
        api=Mock();api.GetAncestor.side_effect=lambda hwnd,root:hwnd
        api.GetForegroundWindow.side_effect=lambda:foreground[0]
        api.GetAsyncKeyState.side_effect=lambda key:0x8000 if key==65 and clock[0]<1.5 else 0
        with patch('human_mouse.u',api),patch('human_mouse.time.monotonic',side_effect=lambda:clock[0]):
            self.assertTrue(mouse.check())
        self.assertEqual(len(activated),1);self.assertGreaterEqual(activated[0],2.6)
        api.keybd_event.assert_not_called();api.mouse_event.assert_not_called()

    def test_failed_first_focus_activation_retries_after_cooldown(self):
        mouse=object.__new__(HumanMouse)
        mouse.hwnd=123;mouse.geometry=(0,0,100,100);mouse.expected=(10,10)
        mouse.position=Mock(return_value=(10,10));mouse.check_context=Mock();mouse.on_pause=Mock()
        mouse.reacquire_idle_seconds=1.2
        clock=[0.];foreground=[456];activated=[]
        def activate():
            activated.append(clock[0])
            if len(activated)==2:foreground[0]=123
        mouse.reacquire_focus=activate;mouse.event=Mock()
        mouse.event.wait.side_effect=lambda seconds:clock.__setitem__(0,clock[0]+.2) or False
        api=Mock();api.GetAncestor.side_effect=lambda hwnd,root:hwnd
        api.GetForegroundWindow.side_effect=lambda:foreground[0];api.GetAsyncKeyState.return_value=0
        with patch('human_mouse.u',api),patch('human_mouse.time.monotonic',side_effect=lambda:clock[0]):
            self.assertTrue(mouse.check())
        self.assertEqual(len(activated),2)
        self.assertGreaterEqual(activated[1]-activated[0],2)
        api.mouse_event.assert_not_called()

    def test_conversation_reacquires_focus_after_idle_without_clicking(self):
        mouse=object.__new__(HumanMouse)
        mouse.hwnd=123;mouse.geometry=(0,0,100,100);mouse.expected=(10,10)
        mouse.position=Mock(return_value=(10,10));mouse.check_context=Mock();mouse.on_pause=Mock()
        mouse.reacquire_idle_seconds=1.2
        clock=[0.];foreground=[456];activated=[]
        def activate():activated.append(clock[0]);foreground[0]=123
        mouse.reacquire_focus=activate;mouse.event=Mock()
        mouse.event.wait.side_effect=lambda seconds:clock.__setitem__(0,clock[0]+.2) or False
        api=Mock();api.GetAncestor.side_effect=lambda hwnd,root:hwnd
        api.GetForegroundWindow.side_effect=lambda:foreground[0];api.GetAsyncKeyState.return_value=0
        with patch('human_mouse.u',api),patch('human_mouse.time.monotonic',side_effect=lambda:clock[0]):
            self.assertTrue(mouse.check())
        self.assertEqual(len(activated),1);self.assertGreaterEqual(activated[0],1.2)
        api.mouse_event.assert_not_called()

    def test_pointer_movement_waits_then_adopts_current_position(self):
        mouse = object.__new__(HumanMouse)
        mouse.hwnd, mouse.geometry, mouse.expected = 123, (0, 0, 100, 100), (0, 0)
        mouse.event = Mock()
        mouse.event.is_set.return_value = False
        mouse.event.wait.return_value = False
        mouse.on_pause = Mock()
        with patch.object(HumanMouse, 'position', return_value=(20, 20)), \
                patch('human_mouse.client', return_value=mouse.geometry), \
                patch('human_mouse.u.GetAsyncKeyState', return_value=0), \
                patch('human_mouse.u.GetAncestor', return_value=123), \
                patch('human_mouse.time.monotonic', side_effect=[0, .6, 1.3]):
            self.assertTrue(mouse.check())
        self.assertEqual(mouse.expected, (20, 20))
        self.assertEqual(mouse.on_pause.call_count, 2)


    def test_rescue_focus_wait_has_a_short_deadline(self):
        from human_mouse import Cancelled
        mouse=object.__new__(HumanMouse)
        mouse.hwnd=123;mouse.event=Mock();mouse.event.wait.return_value=False
        mouse.check_context=Mock();mouse.on_pause=None;mouse.context_wait_seconds=2
        with patch('human_mouse.u.GetForegroundWindow',return_value=456), \
                patch('human_mouse.u.GetAncestor',side_effect=lambda hwnd,root:hwnd), \
                patch('human_mouse.time.monotonic',side_effect=[0,1,2.1]):
            with self.assertRaises(Cancelled):mouse.check()
