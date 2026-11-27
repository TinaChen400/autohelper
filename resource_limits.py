"""Conservative limits for owned inference workers; never change host settings."""
import os
from pathlib import Path
from contextlib import contextmanager
import errno
import time

ROOT = Path(__file__).resolve().parent
CPU_THREADS = 4
GPU_MEMORY_FRACTION = .85


@contextmanager
def process_slot(path, timeout=180):
    """Small OS-backed lock, also available in the lightweight UI runtime."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'\0')
            stream.flush()
        deadline = time.monotonic() + timeout
        while True:
            try:
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError('等待本机模型空闲超时，未启动重复推理') from exc
                time.sleep(.1)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def worker_environment(base=None):
    env = dict(os.environ if base is None else base)
    env.update({name: '2' for name in (
        'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
        'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')})
    env.update(OMP_THREAD_LIMIT='4', TOKENIZERS_PARALLELISM='false',
               CUDA_DEVICE_MAX_CONNECTIONS='1', OLLAMA_NUM_PARALLEL='1',
               OLLAMA_MAX_LOADED_MODELS='1')
    return env


def limited_command(command):
    """Keep interpreter/arguments and cancellation ownership, including -m."""
    command = list(command)
    # Environment/runtime probes and non-Python utility commands are not model
    # entry points; preserve their original command-line semantics.
    if len(command) < 2 or command[1] == '-c':
        return command
    wrapper = str(ROOT / 'resource_worker.py')
    if len(command) > 1 and command[1] == wrapper:
        return command
    return [command[0], wrapper, *command[1:]]


def apply_process_limits():
    """Hard CPU placement bound inherited by children; leave the UI alone."""
    result = {'cpu_limit': CPU_THREADS, 'gpu_allocator_fraction': GPU_MEMORY_FRACTION}
    if os.name != 'nt':
        if hasattr(os, 'sched_getaffinity'):
            allowed = sorted(os.sched_getaffinity(0))
            os.sched_setaffinity(0, set(allowed[:CPU_THREADS]))
        return result
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    handle = kernel.GetCurrentProcess()
    process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(process_mask), ctypes.byref(system_mask)):
        raise ctypes.WinError(ctypes.get_last_error())
    # Respect any pre-existing affinity. This limits placement, not CPU wattage.
    allowed = [bit for bit in range(ctypes.sizeof(ctypes.c_size_t)*8) if process_mask.value & (1 << bit)]
    mask = sum(1 << bit for bit in allowed[:CPU_THREADS])
    if not mask or not kernel.SetProcessAffinityMask(handle, mask):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.SetPriorityClass(handle, 0x4000):  # BELOW_NORMAL_PRIORITY_CLASS
        raise ctypes.WinError(ctypes.get_last_error())
    result['affinity_mask'] = mask
    return result


def configure_torch(torch):
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION, device)
    # No precision, model, context, audio coverage or generation changes.
