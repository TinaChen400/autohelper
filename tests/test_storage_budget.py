import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from audio_lab.storage_budget import require_space,StorageUnavailable


class StorageBudgetTests(unittest.TestCase):
    def test_capture_budget_is_checked_before_creating_any_recording(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)/'new'/'capture'
            with patch('audio_lab.storage_budget.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
                with self.assertRaises(StorageUnavailable):require_space(folder)
            self.assertFalse(folder.exists())

    def test_budget_covers_stereo_pcm_and_preserves_reserve(self):
        with tempfile.TemporaryDirectory() as root:
            with patch('audio_lab.storage_budget.shutil.disk_usage',return_value=SimpleNamespace(free=1024**3)):
                r=require_space(root)
            self.assertEqual(r['required_bytes'],600*48000*4+256*1024**2)
