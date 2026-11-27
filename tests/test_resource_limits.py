"""No native libraries, model loads, network requests or inference in this suite."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import resource_limits as limits
import resource_worker


class ResourceLimitTests(unittest.TestCase):
    def test_environment_replaces_oversubscription_without_mutating_parent(self):
        original={'OMP_NUM_THREADS':'32','OPENBLAS_NUM_THREADS':'32','PATH':'keep','OLLAMA_NUM_PARALLEL':'8'}
        result=limits.worker_environment(original)
        self.assertEqual(original['OMP_NUM_THREADS'],'32')
        self.assertEqual(result['OMP_NUM_THREADS'],'2')
        self.assertEqual(result['OMP_THREAD_LIMIT'],'4')
        self.assertEqual(result['PATH'],'keep')
        self.assertEqual(result['OLLAMA_NUM_PARALLEL'],'1')
        self.assertEqual(result['OLLAMA_MAX_LOADED_MODELS'],'1')

    def test_interpreter_module_and_script_arguments_survive_wrapping(self):
        for original in (['python','-m','audio_lab.overall_delivery_review','question','--device','cpu'],
                         ['python','a script.py','question','--retry-failed']):
            wrapped=limits.limited_command(original)
            self.assertEqual(wrapped[0],original[0])
            self.assertEqual(wrapped[2:],original[1:])
            self.assertEqual(limits.limited_command(wrapped),wrapped)
        self.assertEqual(limits.limited_command(['python','-c','print(1)']),['python','-c','print(1)'])

    def test_torch_gpu_cap_and_thread_settings_use_only_mock(self):
        torch=Mock();torch.cuda.is_available.return_value=True;torch.cuda.device_count.return_value=1
        limits.configure_torch(torch)
        torch.set_num_threads.assert_called_once_with(4)
        torch.set_num_interop_threads.assert_called_once_with(1)
        torch.cuda.set_per_process_memory_fraction.assert_called_once_with(.85,0)

    def test_cpu_runtime_never_initializes_cuda_memory_allocator(self):
        torch=Mock();torch.cuda.is_available.return_value=False
        limits.configure_torch(torch)
        torch.cuda.set_per_process_memory_fraction.assert_not_called()

    @unittest.skipUnless(os.name == 'nt', 'Windows process API contract')
    def test_windows_affinity_respects_existing_allowed_cpus(self):
        kernel=Mock()
        kernel.GetCurrentProcess.return_value=123
        def masks(handle,process,system):
            process._obj.value=0xff00
            system._obj.value=0xffff
            return 1
        kernel.GetProcessAffinityMask.side_effect=masks
        kernel.SetProcessAffinityMask.return_value=1
        kernel.SetPriorityClass.return_value=1
        with patch('ctypes.WinDLL',return_value=kernel):
            state=limits.apply_process_limits()
        self.assertEqual(state['affinity_mask'],0xf00)
        kernel.SetProcessAffinityMask.assert_called_once_with(123,0xf00)
        kernel.SetPriorityClass.assert_called_once_with(123,0x4000)

    @unittest.skipUnless(os.name == 'nt', 'Windows process API contract')
    def test_failed_windows_cpu_limit_stops_before_inference(self):
        kernel=Mock();kernel.GetProcessAffinityMask.return_value=0
        with patch('ctypes.WinDLL',return_value=kernel),patch('ctypes.get_last_error',return_value=5):
            with self.assertRaises(OSError):limits.apply_process_limits()
        kernel.SetProcessAffinityMask.assert_not_called()

    def test_target_module_receives_original_arguments(self):
        with patch.object(sys,'argv',['wrapper']),patch('resource_worker.runpy.run_module') as run:
            resource_worker.run_target(['-m','audio_lab.cpu_delivery_notes','folder'])
            self.assertEqual(sys.argv,['audio_lab.cpu_delivery_notes','folder'])
            run.assert_called_once_with('audio_lab.cpu_delivery_notes',run_name='__main__',alter_sys=True)

    def test_naturalness_default_and_explicit_thread_counts_stay_bounded(self):
        for extra in ([],['--threads','8'],['--threads','2']):
            with patch.object(sys,'argv',['wrapper']),patch.object(sys,'path',list(sys.path)), \
                    patch('resource_worker.runpy.run_path'):
                resource_worker.run_target(['naturalness_trial.py','folder',*extra])
                self.assertLessEqual(int(sys.argv[sys.argv.index('--threads')+1]),4)

    def test_slot_contention_times_out_then_releases_without_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            lock=Path(folder)/'slot.lock'
            with limits.process_slot(lock):
                with self.assertRaises(TimeoutError):
                    with limits.process_slot(lock,timeout=0):
                        self.fail('A second owner acquired the model slot')
            with limits.process_slot(lock,timeout=0):
                pass

    def test_reasoner_request_preserves_model_and_context_but_unloads(self):
        from audio_lab.local_reasoner import request
        payload={'model':'qwen3:8b','keep_alive':'3m','options':{'num_ctx':32768,'num_predict':2300}}
        response=Mock();response.__enter__=Mock(return_value=io.StringIO('{"done":true}'));response.__exit__=Mock(return_value=False)
        opener=Mock();opener.open.return_value=response
        with patch('audio_lab.local_reasoner.urllib.request.build_opener',return_value=opener):
            self.assertEqual(request('/api/chat',payload),{'done':True})
        sent=json.loads(opener.open.call_args.args[0].data)
        self.assertEqual(sent['model'],payload['model'])
        self.assertEqual(sent['options'],{'num_ctx':32768,'num_predict':2300,'num_thread':2})
        self.assertEqual(sent['keep_alive'],0)
        self.assertEqual(payload['keep_alive'],'3m')

    def test_worker_slot_is_shared_by_nested_stages_without_double_lock(self):
        torch=Mock();torch.cuda.is_available.return_value=False
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,{},clear=True), \
                patch.object(sys,'argv',['wrapper','pipeline.py','folder']), \
                patch.object(resource_worker,'ROOT',Path(directory)), \
                patch('resource_worker.apply_process_limits',return_value={}), \
                patch('resource_worker.run_target') as run, \
                patch('model_process.configure_headless_model_errors'), \
                patch('audio_lab.gpu_runtime.cuda_paths',return_value=[]), \
                patch.dict(sys.modules,{'torch':torch}),patch('resource_worker.process_slot') as lock:
            resource_worker.main()
            owner=os.environ['AUTOHELPER_MODEL_SLOT_PID']
            resource_worker.main()
            self.assertEqual(os.environ['AUTOHELPER_MODEL_SLOT_PID'],owner)
            self.assertEqual(lock.call_count,1)
            self.assertEqual(run.call_count,2)
