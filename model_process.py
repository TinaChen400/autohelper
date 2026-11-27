"""Bound the owned pipeline without discarding its recorded inputs."""
import os
import subprocess
import time
from fault_policy import MODEL_PROCESS_SECONDS


def configure_headless_model_errors():
    """Return native loader errors to the worker instead of modal OS dialogs."""
    if os.name!='nt':return None
    import ctypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    # Preserve existing flags. These affect this process and its children,
    # never Windows code-integrity or application-control policy.
    flags=kernel.GetErrorMode() | 0x0001 | 0x0002 | 0x8000
    kernel.SetErrorMode(flags)
    return flags


def stop_owned_tree(process):
    if process.poll() is not None:return
    try:
        if os.name=='nt':
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,timeout=5,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        else:process.terminate()
    finally:
        if process.poll() is None:process.kill()
        process.wait(timeout=5)


def wait_for_model(process,event,timeout=MODEL_PROCESS_SECONDS,clock=time.monotonic,on_tick=None):
    deadline=clock()+timeout
    try:
        while process.poll() is None:
            if event.is_set():raise RuntimeError('已停止模型分析')
            if clock()>=deadline:raise RuntimeError(f'模型进程超过{timeout}秒硬期限，保留录音与已完成阶段')
            if on_tick is not None:on_tick()
            event.wait(.1)
        if process.returncode:raise RuntimeError(f'模型进程异常退出：{process.returncode}')
    finally:
        if process.poll() is None:stop_owned_tree(process)
