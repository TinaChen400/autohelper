"""Native load failures must stay in background-worker diagnostics."""
import json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from model_process import configure_headless_model_errors


class NativeModelErrorsTests(unittest.TestCase):
    @unittest.skipUnless(os.name=='nt','Windows process error modes')
    def test_loader_and_crash_dialog_flags_preserve_existing_process_flags(self):
        kernel=Mock();kernel.GetErrorMode.return_value=0x0004
        with patch('ctypes.WinDLL',return_value=kernel):
            flags=configure_headless_model_errors()
        self.assertEqual(flags,0x8007)
        kernel.SetErrorMode.assert_called_once_with(0x8007)

    def test_cuda_probe_configures_background_errors_before_starting_child(self):
        from audio_lab.runtime_health import probe_cuda
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);exe=root/'audio_lab/.venv_gpu/Scripts/python.exe'
            exe.parent.mkdir(parents=True);exe.write_bytes(b'not executed')
            calls=[]
            def guard():calls.append('guard')
            def run(*args,**kwargs):
                calls.append('run')
                return SimpleNamespace(returncode=0,stdout=json.dumps({'cuda':True,'kernel_sum':523776.0}))
            with patch('model_process.configure_headless_model_errors',side_effect=guard), \
                 patch('audio_lab.runtime_health.subprocess.run',side_effect=run):
                self.assertTrue(probe_cuda(root,force=True)['ready'])
            self.assertEqual(calls,['guard','run'])


if __name__=='__main__':unittest.main()
