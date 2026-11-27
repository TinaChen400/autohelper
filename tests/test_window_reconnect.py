import unittest
from unittest.mock import Mock, patch

from dynamic_app import DynamicApp


class WindowReconnectTests(unittest.TestCase):
    def app(self, replacements):
        app = object.__new__(DynamicApp)
        app.combo = Mock()
        app.combo.current.return_value = 0
        app.items = [(10, 'KVMQ1')]
        app.root = Mock()
        app.root.winfo_id.return_value = 99
        app.hwnd = None
        app.refresh = Mock(side_effect=lambda: setattr(app, 'items', replacements))
        return app

    @patch('dynamic_app.u.GetAncestor', side_effect=lambda handle, _: handle)
    @patch('dynamic_app.u.IsWindow', side_effect=lambda handle: handle != 10)
    def test_reconnect_uses_unique_replacement(self, *_):
        app = self.app([(20, 'KVMQ1'), (30, 'Other')])
        self.assertEqual(app.select_window(), 20)
        self.assertEqual(app.hwnd, 20)
        app.refresh.assert_called_once()

    @patch('dynamic_app.u.IsWindow', side_effect=lambda handle: handle != 10)
    def test_duplicate_or_missing_target_requires_selection(self, *_):
        for replacements in ([], [(20, 'KVMQ1'), (30, 'KVMQ1')]):
            app = self.app(replacements)
            with self.assertRaisesRegex(RuntimeError, '请重新选择'):
                app.select_window()
            self.assertIsNone(app.hwnd)
            app.combo.set.assert_called_once_with('')

    @patch('dynamic_app.u.GetAncestor', side_effect=lambda handle, _: handle)
    @patch('dynamic_app.u.IsWindow', return_value=True)
    def test_live_selection_is_preserved(self, *_):
        app = self.app([])
        self.assertEqual(app.select_window(), 10)
        app.refresh.assert_not_called()
