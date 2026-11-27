"""Offline replay of the Nov 26 guardian's frequent durable heartbeat writes."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fault_guard import Guardian, GUARD_SNAPSHOT_SECONDS, guard_compatibility, monitor_lost, read


class GuardianWriteRateTests(unittest.TestCase):
    def make_guard(self, root, now):
        process = Mock(created='birth')
        process.state.return_value = 'alive'
        with patch('fault_guard.ProcessRef', return_value=process):
            guard = Guardian(root, process_ref=lambda _: process, clock=lambda: 1000 + now[0],
                             monotonic=lambda: now[0])
        return guard, process

    def status(self, now, **changes):
        return dict(run_id='run', pid=123, process_created='birth', running=True,
                    heartbeat_epoch=1000 + now[0], task_id='task', **changes)

    def test_real_incident_idle_snapshot_rate_and_readiness(self):
        fixture = Path(__file__).parent / 'fixtures/nov26_guardian_write_rate/guardian_at_crash.json'
        self.assertEqual(json.loads(fixture.read_text())['pid'], 17440)
        with tempfile.TemporaryDirectory() as tmp:
            now = [0.]
            guard, process = self.make_guard(tmp, now)
            from fault_guard import write_json
            with patch('fault_guard.write_json', wraps=write_json) as writes:
                for tick in range(101):
                    now[0] = tick / 10
                    guard.tick({})
                    ok, _ = guard_compatibility(tmp, now=1000 + now[0], process_ref=lambda _: process)
                    self.assertTrue(ok)
                    self.assertFalse(monitor_lost(read(guard.folder / 'status.json'),
                                                  now=1000 + now[0], process_ref=lambda _: process))
                self.assertEqual(writes.call_count, 11)  # Previously 101 fsynced snapshots.

    def test_armed_watch_and_status_coalesce_but_memory_gets_every_poll(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = [0.]
            guard, _ = self.make_guard(tmp, now)
            from fault_guard import write_json
            with patch('fault_guard.write_json', wraps=write_json) as writes:
                for tick in range(101):
                    now[0] = tick / 10
                    status = self.status(now)
                    status['progress'] = {'label': str(tick)}
                    guard.tick(status)
                    self.assertEqual(guard.state['active']['progress'], status['progress'])
                self.assertEqual(writes.call_count, 22)  # watch + status, formerly 202.
            self.assertEqual(read(guard.folder / 'watch.json')['active']['heartbeat_epoch'], 1010)

    def test_task_transition_and_fault_publish_inside_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = [0.]
            guard, _ = self.make_guard(tmp, now)
            guard.tick(self.status(now))
            now[0] = .1
            status = self.status(now)
            status['task_id'] = 'next'
            guard.tick(status)
            self.assertEqual(read(guard.folder / 'watch.json')['active']['task_id'], 'next')
            self.assertEqual(read(guard.folder / 'status.json')['active']['task_id'], 'next')
            guard.publish_status('handling', status)
            self.assertEqual(read(guard.folder / 'status.json')['state'], 'handling')
            guard.state['last_incident'] = 'incident'
            guard.publish_status('idle')
            self.assertEqual(read(guard.folder / 'status.json')['last_incident'], 'incident')

    def test_fault_detection_does_not_wait_for_next_snapshot(self):
        for failure in ('gone', 'cancel', 'repeated', 'heartbeat', 'worker', 'model'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                now = [0.]
                guard, process = self.make_guard(tmp, now)
                guard.tick(self.status(now))
                now[0] = .1
                status = self.status(now)
                if failure == 'gone': process.state.return_value = 'gone'
                if failure == 'cancel': status['cancel_requested'] = True
                if failure == 'repeated': status['repeated_fault_count'] = 3
                if failure == 'heartbeat': status['heartbeat_epoch'] = 984
                if failure == 'worker':
                    status['answer_worker'] = {'run_id': 'run', 'checkpoint_epoch': 900,
                                               'finished': False, 'deadline_epoch': None}
                if failure == 'model':
                    status.update(analysis_active=True, analysis_started_epoch=0)
                guard.handle = Mock()
                guard.tick(status)
                guard.handle.assert_called_once()

    def test_critical_watch_save_and_failed_write_are_not_throttled(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = [0.]
            guard, _ = self.make_guard(tmp, now)
            guard.save()
            now[0] = .1
            guard.state['pending_incident'] = {'id': 'critical'}
            guard.save()
            self.assertIn('pending_incident', read(guard.folder / 'watch.json'))
            with patch('fault_guard.write_json', side_effect=OSError('disk unavailable')):
                with self.assertRaises(OSError): guard.publish_status('idle')
            self.assertIsNone(guard.last_status_write)
            guard.publish_status('idle')
            self.assertEqual(read(guard.folder / 'status.json')['state'], 'idle')

    def test_lost_guard_still_fails_existing_deadlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = [0.]
            guard, process = self.make_guard(tmp, now)
            guard.tick({})
            self.assertLess(GUARD_SNAPSHOT_SECONDS, 3)
            self.assertFalse(guard_compatibility(tmp, now=1003.1, process_ref=lambda _: process)[0])
            self.assertTrue(monitor_lost(read(guard.folder / 'status.json'), now=1015,
                                         process_ref=lambda _: process))
