import unittest
from unittest.mock import Mock
from focus_handoff import activate_remote_window


class FocusHandoffTests(unittest.TestCase):
    def setup_api(self):
        api=Mock();kernel=Mock();kernel.GetCurrentThreadId.return_value=11
        api.GetAncestor.side_effect=lambda hwnd,root:hwnd
        api.GetWindowThreadProcessId.return_value=22
        api.AttachThreadInput.return_value=True
        return api,kernel

    def test_background_activation_retries_then_detaches_input_threads(self):
        api,kernel=self.setup_api();foreground=[456]
        api.GetForegroundWindow.side_effect=lambda:foreground[0]
        def activate(hwnd):
            if api.AttachThreadInput.call_count:foreground[0]=hwnd
        api.SetForegroundWindow.side_effect=activate
        self.assertTrue(activate_remote_window(123,api,kernel))
        self.assertEqual(api.SetForegroundWindow.call_count,2)
        self.assertEqual([call.args for call in api.AttachThreadInput.call_args_list],[(11,22,True),(11,22,False)])
        api.mouse_event.assert_not_called();api.keybd_event.assert_not_called();api.SetCursorPos.assert_not_called()

    def test_denied_focus_does_not_claim_success(self):
        api,kernel=self.setup_api();api.GetForegroundWindow.return_value=456
        self.assertFalse(activate_remote_window(123,api,kernel))
        api.AttachThreadInput.assert_any_call(11,22,False)

    def test_detaches_after_activation_exception(self):
        api,kernel=self.setup_api();api.GetForegroundWindow.return_value=456
        api.SetForegroundWindow.side_effect=[False,RuntimeError('failure')]
        with self.assertRaises(RuntimeError):activate_remote_window(123,api,kernel)
        api.AttachThreadInput.assert_any_call(11,22,False)

    def test_already_focused_does_not_attach_threads(self):
        api,kernel=self.setup_api();api.GetForegroundWindow.return_value=123
        self.assertTrue(activate_remote_window(123,api,kernel))
        api.AttachThreadInput.assert_not_called();api.SetForegroundWindow.assert_not_called()


if __name__=='__main__':unittest.main()
