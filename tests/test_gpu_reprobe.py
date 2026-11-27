import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from audio_lab.runtime_health import probe_cuda


class GPUReprobeTests(unittest.TestCase):
    def test_policy_failure_is_short_cached_and_can_be_explicitly_rechecked(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/'audio_lab/.venv_gpu/Scripts/python.exe'
            exe.parent.mkdir(parents=True);exe.write_bytes(b'fake')
            failed=SimpleNamespace(returncode=1,stderr='WinError 4551',stdout='')
            ready=SimpleNamespace(returncode=0,stderr='',stdout=json.dumps({'cuda':True,'kernel_sum':523776.0,'torch':'test'}))
            with patch('audio_lab.runtime_health.subprocess.run',side_effect=[failed,ready]) as run,patch('audio_lab.runtime_health.time.time',return_value=1000):
                self.assertFalse(probe_cuda(tmp)['ready'])
                self.assertTrue(probe_cuda(tmp)['cached'])
                self.assertTrue(probe_cuda(tmp,force=True)['ready'])
                self.assertEqual(run.call_count,2)
                self.assertIn('torch.arange',run.call_args.args[0][-1])

    def test_import_and_cuda_flag_alone_do_not_prove_kernel_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/'audio_lab/.venv_gpu/Scripts/python.exe'
            exe.parent.mkdir(parents=True);exe.write_bytes(b'fake')
            result=SimpleNamespace(returncode=0,stderr='',stdout='{"cuda":true,"torch":"test"}')
            with patch('audio_lab.runtime_health.subprocess.run',return_value=result):
                self.assertFalse(probe_cuda(tmp)['ready'])


if __name__=='__main__':unittest.main()
