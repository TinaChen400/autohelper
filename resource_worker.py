"""Run one existing Python model entry point with inherited resource bounds."""
import json
import os
from pathlib import Path
import runpy
import sys

from resource_limits import ROOT, worker_environment, apply_process_limits, configure_torch, process_slot


def run_target(arguments):
    if not arguments:
        raise ValueError('Missing model worker entry point')
    if arguments[0] == '-m':
        module, *rest = arguments[1:]
        sys.argv = [module, *rest]
        runpy.run_module(module, run_name='__main__', alter_sys=True)
    else:
        script, *rest = arguments
        if Path(script).name == 'naturalness_trial.py':
            # Its legacy default is eight threads on this 32-thread machine.
            if '--threads' in rest:
                index = rest.index('--threads') + 1
                rest[index] = str(min(4, int(rest[index])))
            else:
                rest.extend(['--threads', '4'])
        sys.argv = [script, *rest]
        sys.path.insert(0, str(Path(script).resolve().parent))
        runpy.run_path(script, run_name='__main__')


def main():
    os.environ.update(worker_environment())
    state = apply_process_limits()
    from model_process import configure_headless_model_errors
    configure_headless_model_errors()
    from audio_lab.gpu_runtime import cuda_paths
    dll_handles = cuda_paths()  # Keep DLL directory handles alive through inference.
    lock_path = ROOT / 'artifacts/model_pipeline.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # A child stage inherits the slot; its coordinator retains the file lock.
    # Internal stages are sequential, avoiding nested acquisition deadlocks.
    inherited = os.environ.get('AUTOHELPER_MODEL_SLOT_PID')
    from contextlib import nullcontext
    with nullcontext() if inherited else process_slot(lock_path, timeout=180):
        if not inherited:
            os.environ['AUTOHELPER_MODEL_SLOT_PID'] = str(os.getpid())
        import torch
        configure_torch(torch)
        report = ROOT / 'artifacts/resource_limits' / (str(os.getpid()) + '.json')
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({**state, 'pid': os.getpid(), 'entry': sys.argv[1:],
                                     'model_slot_pid': os.environ['AUTOHELPER_MODEL_SLOT_PID']}), encoding='utf-8')
        run_target(sys.argv[1:])


if __name__ == '__main__':
    main()
