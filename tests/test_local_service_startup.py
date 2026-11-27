import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import Mock, patch

from audio_lab.local_service import ensure_service


class LocalServiceStartupTests(unittest.TestCase):
    def test_ready_service_does_not_launch_another_process(self):
        with patch('audio_lab.local_service.request', return_value={
                'models': [{'name': 'qwen3:8b', 'size': 5_000_000_000}]}), \
                patch('audio_lab.local_service.subprocess.Popen') as launch:
            self.assertFalse(ensure_service('.')['started'])
        launch.assert_not_called()

    def test_cancelled_start_does_not_contact_or_launch_service(self):
        cancel = threading.Event()
        cancel.set()
        with patch('audio_lab.local_service.request') as request, \
                patch('audio_lab.local_service.subprocess.Popen') as launch:
            with self.assertRaisesRegex(RuntimeError, '已取消'):
                ensure_service('.', cancel)
        request.assert_not_called()
        launch.assert_not_called()

    def test_cold_start_can_become_ready_after_old_fifteen_second_limit(self):
        clock = [0.]
        cancel = Mock()
        cancel.is_set.return_value = False
        cancel.wait.side_effect = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
        def request(*args, **kwargs):
            if clock[0] < 20:
                raise urllib.error.URLError('starting')
            return {'models': [{'name': 'qwen3:8b', 'size': 5_000_000_000}]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            exe = root / 'ollama.exe'
            exe.touch()
            model_root = root / 'models'
            manifest = model_root / 'manifests/registry.ollama.ai/library/qwen3/8b'
            manifest.parent.mkdir(parents=True)
            manifest.touch()
            status = Mock()
            process = Mock(pid=123)
            process.poll.return_value = None
            with patch.dict('os.environ', {'OLLAMA_MODELS': str(model_root)}), \
                    patch('audio_lab.local_service.shutil.which', return_value=str(exe)), \
                    patch('audio_lab.local_service.request', side_effect=request), \
                    patch('audio_lab.local_service.time.monotonic', side_effect=lambda: clock[0]), \
                    patch('audio_lab.local_service.subprocess.Popen', return_value=process) as launch:
                result = ensure_service(root, cancel, on_status=status)
            self.assertTrue(result['started'])
            self.assertGreaterEqual(clock[0], 20)
            self.assertLess(clock[0], 60)
            self.assertEqual(launch.call_args.kwargs['env']['OLLAMA_NO_CLOUD'], '1')
            status.assert_called_once()


if __name__ == '__main__':
    unittest.main()
