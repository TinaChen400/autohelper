import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from stop_requests import StopRequestQueue, queue_stop, resolve


class StopRequestQueueTests(unittest.TestCase):
    def test_new_resolved_replaced_and_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            queue = StopRequestQueue(root)
            self.assertEqual(list(queue.pending()), [])
            path = queue_stop(root, 'first', 123, 'test')
            self.assertEqual(list(queue.pending())[0][1]['run_id'], 'first')
            resolve(path, {'confirmed': True})
            self.assertEqual(list(queue.pending()), [])
            path.unlink()
            queue_stop(root, 'first', 123, 'new request')
            self.assertEqual(list(queue.pending())[0][1]['reason'], 'new request')
            path.unlink()
            self.assertEqual(list(queue.pending()), [])
            self.assertEqual(queue.cached, {})

    def test_unchanged_history_is_not_reopened(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index in range(20):
                resolve(queue_stop(root, str(index), 123, 'test'), {})
            queue = StopRequestQueue(root)
            self.assertEqual(list(queue.pending()), [])
            with patch.object(Path, 'read_text', side_effect=AssertionError('reopened history')):
                for _ in range(10):
                    self.assertEqual(list(queue.pending()), [])
            path = queue_stop(root, 'new', 123, 'new request')
            request = list(queue.pending())[0][1]
            request['resolved'] = True
            self.assertEqual(list(queue.pending())[0][0], path)

    def test_corrupt_or_locked_request_retried_without_stale_answer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = queue_stop(root, 'first', 123, 'test')
            queue = StopRequestQueue(root)
            self.assertEqual(len(list(queue.pending())), 1)
            path.write_text('{', encoding='utf-8')
            self.assertEqual(list(queue.pending()), [])
            path.write_text(json.dumps({'run_id': 'first'}), encoding='utf-8')
            with patch.object(Path, 'read_text', side_effect=PermissionError):
                self.assertEqual(list(queue.pending()), [])
            self.assertEqual(len(list(queue.pending())), 1)
            path.write_text('[]', encoding='utf-8')
            self.assertEqual(list(queue.pending()), [])

    def test_in_place_external_change_is_reconciled_within_one_second(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = queue_stop(root, 'first', 123, 'test')
            resolve(path, {})
            now = [0.]
            queue = StopRequestQueue(root, clock=lambda: now[0])
            self.assertEqual(list(queue.pending()), [])
            path.write_text(json.dumps({'run_id': 'first'}), encoding='utf-8')
            now[0] = 1.01
            self.assertEqual(list(queue.pending())[0][1]['run_id'], 'first')


if __name__ == '__main__':
    unittest.main()
