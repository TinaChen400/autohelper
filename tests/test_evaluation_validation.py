import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from evaluation_validation import evaluation_only


class EvaluationScopeTests(unittest.TestCase):
    def test_live_probe_uses_real_tracker_and_runs_once(self):
        import time
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import Mock
        from playback import Reading
        from evaluation_validation import prepare_live_tracker_probe
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'artifacts').mkdir();session=root/'session';session.mkdir()
            identity='a'*32
            (root/'artifacts/evaluation_validation_scope.json').write_text(json.dumps(dict(
                active=True,mode='evaluation_only',target_hwnd=123,expires_epoch=time.time()+60,
                id=identity,exercise_partial_timer_once=True)),encoding='utf-8')
            flow=SimpleNamespace(hwnd=123,directory=session,known_readings={'Input':Reading('idle',0,9)},
                observe_players=Mock(return_value=(np.zeros((10,10,3),np.uint8),{'Input':Reading('idle',0,9)})),log=Mock())
            def log(kind,**fields):pass
            flow.log=log
            prepare_live_tracker_probe(flow,('Input',),root)
            expected,tracker=flow.validation_prepared_tracker
            self.assertEqual(expected,('Input',));self.assertFalse(tracker.segments['Input'].done)
            self.assertIsNone(tracker.segments['Input'].previous)
            marker=root/'artifacts'/('evaluation_boundary_probe_'+identity+'.json')
            self.assertTrue(json.loads(marker.read_text())['verified'])
            prepare_live_tracker_probe(flow,('Input',),root)
            self.assertEqual(flow.observe_players.call_count,1)

    def test_only_explicit_active_unexpired_target_is_restricted(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'artifacts').mkdir()
            path=root/'artifacts/evaluation_validation_scope.json'
            data=dict(active=True,mode='evaluation_only',target_hwnd=123,expires_epoch=200)
            path.write_text(json.dumps(data),encoding='utf-8')
            self.assertTrue(evaluation_only(123,root,100))
            self.assertFalse(evaluation_only(124,root,100))
            self.assertFalse(evaluation_only(123,root,201))
            data['active']=False;path.write_text(json.dumps(data),encoding='utf-8')
            self.assertFalse(evaluation_only(123,root,100))

    def test_scoped_stop_never_launches_a_navigation_process(self):
        from remote_timer import stop_remote_timer
        with patch('evaluation_validation.evaluation_only',return_value=True),patch('subprocess.Popen') as launch:
            self.assertTrue(stop_remote_timer(123,'unused')['navigation_blocked'])
        launch.assert_not_called()
