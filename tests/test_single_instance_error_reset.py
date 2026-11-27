import ctypes,unittest
from unittest.mock import Mock,patch
from single_instance import SingleInstance


class LastErrorResetTests(unittest.TestCase):
    def test_stale_already_exists_error_cannot_reject_a_new_mutex(self):
        api=Mock();api.CreateMutexW.return_value=123
        ctypes.set_last_error(183)
        with patch('single_instance.ctypes.WinDLL',return_value=api):
            instance=SingleInstance('D:/Dev/autohelper')
            self.assertTrue(instance.acquire())
            instance.close()

    def test_actual_existing_mutex_is_still_rejected(self):
        api=Mock()
        def existing(*args):ctypes.set_last_error(183);return 123
        api.CreateMutexW.side_effect=existing
        with patch('single_instance.ctypes.WinDLL',return_value=api):
            self.assertFalse(SingleInstance('D:/Dev/autohelper').acquire())
        api.CloseHandle.assert_called_once_with(123)
