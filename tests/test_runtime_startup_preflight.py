import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from audio_lab.runtime_health import RuntimeUnavailable, require_cuda
from conversation_auto import conversation_work


class RuntimeStartupTests(unittest.TestCase):
    def test_normal_agent_launcher_also_checks_runtime_before_ui(self):
        app=SimpleNamespace(conversation_direct_audio_review=False,
                            conversation_agent_assisted_submit=True,activate=Mock())
        with patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('blocked')), \
                patch('audio_lab.runtime_health.require_cpu_audio',side_effect=RuntimeUnavailable('CPU blocked')), \
                patch('audio_lab.local_service.ensure_service') as service:
            with self.assertRaises(RuntimeUnavailable):
                conversation_work(app,123)(Mock(),Mock())
        service.assert_not_called()
        app.activate.assert_not_called()

    def test_blocked_direct_runtime_stops_before_service_or_ui(self):
        app=SimpleNamespace(conversation_direct_audio_review=True,activate=Mock())
        send=Mock()
        with patch('audio_lab.runtime_health.require_cuda',side_effect=RuntimeUnavailable('blocked')), \
                patch('audio_lab.local_service.ensure_service') as service:
            with self.assertRaises(RuntimeUnavailable):
                conversation_work(app,123)(Mock(),send)
        service.assert_not_called()
        app.activate.assert_not_called()
        self.assertIn('先检查',send.call_args.args[1])

    def test_policy_error_is_actionable_without_traceback_in_ui(self):
        with patch('audio_lab.runtime_health.probe_cuda',return_value={
                'ready':False,'reason':'Traceback: WinError 4551 blocked torch_python.dll'}):
            with self.assertRaises(RuntimeUnavailable) as caught:
                require_cuda('.')
        message=str(caught.exception)
        self.assertIn('Smart App Control',message)
        self.assertIn('cuda_probe.json',message)
        self.assertNotIn('Traceback',message)


if __name__=='__main__':
    unittest.main()
