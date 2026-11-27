import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from workflow import Workflow
from playback import Reading


class UnknownTimerRecoveryTests(unittest.TestCase):
    def test_first_valid_clock_recovers_from_unknown_baseline(self):
        flow=object.__new__(Workflow)
        flow.last_readings={'B':{'state':'active','current':None,'total':None}}
        flow.status=Mock();flow.log=Mock();flow.page_snapshot=Mock(return_value=object())
        flow.detector=object();flow.targets={'B':object()}
        flow.mouse=SimpleNamespace(wait_observation=Mock())
        with patch('workflow.read_players',return_value={'B':Reading('active',15,28)}):
            flow.wait_stalled_playback()
        self.assertEqual(flow.log.call_args.args[0],'playback_stall_recovered')
