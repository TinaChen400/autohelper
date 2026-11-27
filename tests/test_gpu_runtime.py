import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from audio_lab.model_runtime import executable,fingerprint
from audio_lab.naturalness_trial import choose_device
from audio_lab import pipeline


class GPURuntimeTests(unittest.TestCase):
    def test_failed_gpu_asr_retries_cpu_once_without_duplicate_output_argument(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as directory:
            folder=Path(directory);commands=[]
            def select(stage,fallback=False):return 'cpu-python' if fallback else 'gpu-python'
            def run(folder,command,*args,**kwargs):
                commands.append(command)
                (folder/'asr_report.json').write_text(json.dumps({'transcripts':{'A':'CPU text'} if command[0]=='cpu-python' else {'B':'partial GPU'}}))
                return SimpleNamespace(returncode=0 if command[0]=='cpu-python' else 1)
            with patch('audio_lab.model_runtime.executable',side_effect=select),patch.object(pipeline,'run_cancellable',side_effect=run):
                _,error=pipeline.run_stage(folder,'asr','evaluate_clips.py',['--stage','asr'])
            self.assertIsNone(error)
            self.assertEqual([command[0] for command in commands],['gpu-python','cpu-python'])
            self.assertTrue(all(command.count('--output')==1 for command in commands))
            self.assertEqual(json.loads((folder/'asr_report.json').read_text())['transcripts'],{'A':'CPU text'})
    def test_only_validated_matching_environment_can_be_selected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as directory:
            root=Path(directory)/'audio_lab';root.mkdir()
            cpu=str(root/'.venv/Scripts/python.exe');gpu=str(root/'.venv_gpu/Scripts/python.exe')
            self.assertEqual(executable('naturalness',root=root),cpu)
            for name in ('naturalness_trial.py','model_runtime.py','pipeline.py','torch_asr.py',
                '.venv_gpu/Scripts/python.exe','.venv_gpu/Lib/site-packages/cpu_dependencies.pth',
                '.venv_gpu/Lib/site-packages/torch/version.py','.venv_gpu/Lib/site-packages/torchvision/version.py',
                '.venv_gpu/Lib/site-packages/torchaudio/version.py'):
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'validated')
            ready=root.parent/'artifacts/gpu_environment_validation.json';ready.parent.mkdir()
            ready.write_text(json.dumps({'enabled':True,'stage':'naturalness','fingerprint':fingerprint(root)}))
            self.assertEqual(executable('naturalness',root=root),gpu)
            self.assertEqual(executable('asr',root=root),cpu)
            ready.write_text(json.dumps({'enabled':True,'stages':['naturalness','asr'],'fingerprint':fingerprint(root)}))
            self.assertEqual(executable('asr',root=root),gpu)
            self.assertEqual(executable('naturalness',fallback=True,root=root),cpu)
            (root/'naturalness_trial.py').write_bytes(b'changed')
            self.assertEqual(executable('naturalness',root=root),cpu)

    def test_insufficient_gpu_memory_uses_cpu_without_reducing_repetitions(self):
        torch=Mock();torch.cuda.is_available.return_value=True
        torch.cuda.mem_get_info.return_value=(3*1024**3,12*1024**3)
        self.assertEqual(choose_device(torch,'auto'),'cpu')
        with self.assertRaises(RuntimeError):choose_device(torch,'cuda')
        torch.cuda.mem_get_info.return_value=(6*1024**3,12*1024**3)
        self.assertEqual(choose_device(torch,'auto'),'cuda')
        torch.cuda.reset_mock();self.assertEqual(choose_device(torch,'cpu'),'cpu')
        torch.cuda.is_available.assert_not_called()

    def test_failed_gpu_child_retries_original_cpu_runtime_once(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as directory:
            folder=Path(directory);commands=[]
            def select(stage,fallback=False):return 'cpu-python' if fallback else 'gpu-python'
            def run(folder,command,*args,**kwargs):
                commands.append(command)
                if command[0]=='cpu-python':
                    (folder/'naturalness.json').write_text('{"scores":{}}')
                    return SimpleNamespace(returncode=0)
                return SimpleNamespace(returncode=1)
            with patch('audio_lab.model_runtime.executable',side_effect=select), \
                    patch.object(pipeline,'run_cancellable',side_effect=run):
                _,error=pipeline.run_stage(folder,'naturalness','naturalness_trial.py',[])
            self.assertIsNone(error)
            self.assertEqual([command[0] for command in commands],['gpu-python','cpu-python'])
            self.assertTrue((folder/'naturalness_first_failure.log').exists())
