"""Preserve the failed live receipt without labeling the speed goal passed."""
import json
import tempfile
import unittest
from pathlib import Path
from scripts.replay_live_startup_latency import audit

FIXTURE=Path(__file__).parent/'fixtures/nov27_live_startup_miss'

class LiveStartupReceiptTests(unittest.TestCase):
    def test_observed_84_second_startup_is_still_a_failed_20_second_goal(self):
        result=audit(FIXTURE)
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['seconds_from_start_click'],84.619,places=3)

    def test_phase_only_clock_cannot_exclude_service_and_guard_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name in ('start_clicked.json','first_reference_click.json'):
                (folder/name).write_bytes((FIXTURE/name).read_bytes())
            click=json.loads((folder/'first_reference_click.json').read_text())
            click['seconds_from_identify']=1.
            (folder/'first_reference_click.json').write_text(json.dumps(click))
            self.assertFalse(audit(folder)['passed'])
