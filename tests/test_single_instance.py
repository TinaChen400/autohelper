import os
from pathlib import Path
import tempfile
import unittest

from single_instance import SingleInstance


@unittest.skipUnless(os.name=='nt','Windows process coordination')
class SingleInstanceTests(unittest.TestCase):
    def test_duplicate_is_blocked_until_owner_releases_guard(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as root:
            first=SingleInstance(root);duplicate=SingleInstance(root);replacement=SingleInstance(root)
            try:
                self.assertTrue(first.acquire())
                self.assertFalse(duplicate.acquire())
                duplicate.close()
                self.assertFalse(replacement.acquire())
                first.close();first.close()
                self.assertTrue(replacement.acquire())
            finally:
                first.close();duplicate.close();replacement.close()

    def test_separate_workspaces_do_not_block_each_other(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as root:
            first=SingleInstance(Path(root)/'one');second=SingleInstance(Path(root)/'two')
            try:
                self.assertTrue(first.acquire());self.assertTrue(second.acquire())
            finally:first.close();second.close()


class ExistingWindowTests(unittest.TestCase):
    def fixture(self):
        import json
        from unittest.mock import Mock
        temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts')
        self.addCleanup(temp.cleanup);root=Path(temp.name)
        (root/'artifacts').mkdir()
        (root/'artifacts/assistant_runtime_status.json').write_text(
            json.dumps({'pid':123,'process_created':'birth'}),encoding='utf-8')
        ref=Mock();ref.return_value.state.return_value='alive'
        return SingleInstance(root),ref,Mock(return_value=True)

    def test_restores_only_this_workspaces_verified_process(self):
        owner,ref,restore=self.fixture()
        windows=lambda:[(10,456,'向日葵助手 · 自动答题'),(20,123,'向日葵助手 · 自动答题')]
        self.assertTrue(owner.show_existing(ref,windows,restore))
        ref.return_value.state.assert_called_once_with('birth')
        restore.assert_called_once_with(20)

    def test_recycled_pid_never_activates_unrelated_window(self):
        owner,ref,restore=self.fixture();ref.return_value.state.return_value='gone'
        self.assertFalse(owner.show_existing(ref,lambda:[(20,123,'向日葵助手 · 自动答题')],restore))
        restore.assert_not_called()

    def test_ambiguous_or_missing_window_does_not_report_success(self):
        owner,ref,restore=self.fixture()
        for windows in ([],[(20,123,'Other')],[(20,123,'向日葵助手 · 自动答题'),(21,123,'向日葵助手 · 自动答题')]):
            self.assertFalse(owner.show_existing(ref,lambda:windows,restore))
        restore.assert_not_called()


if __name__=='__main__':unittest.main()
