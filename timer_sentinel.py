"""Per-run third process: survives loss of both the UI and primary guardian.

It never supplies a second stop permission. The durable handover claim remains
the only authority to touch the timer, including after process crashes.
"""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from audio_lab.durable_io import write_json


def folder(root, run):
    location=Path(root)/'artifacts'/'timer_sentinel'/hashlib.sha256(run.encode()).hexdigest()
    location.mkdir(parents=True,exist_ok=True)
    return location


def identity_state(identity, process_ref):
    if not identity.get('pid') or not identity.get('process_created'):
        return 'unknown'
    process=process_ref(identity['pid'])
    try:return process.state(identity['process_created'])
    finally:process.close()


def armed_runs(root):
    """Include arms not yet visible in runtime, watch, or the stop queue."""
    from fault_guard import read
    for path in (Path(root)/'artifacts/timer_sentinel').glob('*/arm.json'):
        if (path.parent/'cancel.json').exists():continue
        record=read(path)
        if isinstance(record.get('run_id'),str) and record['run_id']:
            yield record['run_id']


def arm(root, run, assistant, guard, hwnd, process_ref=None, launch=None, timeout=10):
    """Wait for a pinned third-process acknowledgment before starting work."""
    from fault_guard import ProcessRef, GUARD_BUILD, read
    process_ref=process_ref or ProcessRef
    if identity_state(assistant,process_ref)!='alive':
        raise RuntimeError('无法确认助手进程身份，不能启用独立救援。')
    location=folder(root,run)
    write_json(location/'arm.json',{'run_id':run,'assistant':assistant,'guard':guard,
        'hwnd':hwnd,'armed_epoch':time.time(),'build':GUARD_BUILD})
    command=[sys.executable,str(Path(root)/'timer_sentinel.py'),run]
    child=(launch or subprocess.Popen)(command,cwd=str(root),
        creationflags=getattr(subprocess,'DETACHED_PROCESS',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0),
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    launcher=process_ref(child.pid)
    try:launcher_created=launcher.created
    finally:launcher.close()
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        ready=read(location/'status.json')
        if launcher_created is None:
            launcher=process_ref(child.pid)
            try:launcher_created=launcher.created
            finally:launcher.close()
        # Windows venv python.exe is a redirector: Popen.pid can identify the
        # launcher while the interpreter that acknowledges has a different PID.
        # Accept only its pinned direct child, never an arbitrary live process.
        owned=(ready.get('pid')==child.pid or
            launcher_created is not None and ready.get('parent_pid')==child.pid
            and ready.get('parent_created')==launcher_created)
        if (ready.get('run_id')==run and ready.get('build')==GUARD_BUILD
                and owned and child.poll() is None and ready.get('state')=='armed'
                and identity_state(ready,process_ref)=='alive'):
            return child
        if child.poll() is not None:break
        time.sleep(.05)
    # No answer task was launched. Retire this arm so a late startup cannot
    # later stop an unrelated timer after the UI has refused to start.
    write_json(location/'startup_failure.json',{'launcher_pid':child.pid,
        'launcher_created':launcher_created,'returncode':str(child.poll()),
        'ready':read(location/'status.json'),'expected_build':GUARD_BUILD})
    write_json(location/'cancel.json',{'reason':'救援启动未确认，未开始答题'})
    raise RuntimeError('独立救援未确认就绪，本轮未开始；请重新启动助手后再试。')


def tick(root, arm_record, process_ref, recover):
    """Pure decision seam used by offline tests; recover is the existing gate."""
    from fault_guard import read, GUARD_BUILD
    from stop_requests import queue_stop
    from timer_handover import state
    run=arm_record['run_id'];location=folder(root,run)
    if (location/'cancel.json').exists():return True
    decision=state(root,run)
    if decision['state'] in ('manual','confirmed'):return True
    runtime=read(Path(root)/'artifacts/assistant_runtime_status.json')
    # A newer run belongs to a different timer session. Never act on it.
    if (runtime.get('run_id')!=run and
            runtime.get('run_started_epoch',0)>arm_record['armed_epoch']):return True
    if identity_state(arm_record['assistant'],process_ref)!='gone':return False
    latest=read(Path(root)/'artifacts/fault_guard/status.json')
    guard=latest if latest.get('build')==GUARD_BUILD else arm_record['guard']
    if identity_state(guard,process_ref)!='gone':return False
    # Recheck immediately before publishing. A simultaneous manual takeover
    # still wins at begin_stop inside recover, even after this second check.
    if state(root,run)['state']=='manual':return True
    hwnd=runtime.get('target_hwnd') if runtime.get('run_id')==run else None
    queue_stop(root,run,hwnd or arm_record.get('hwnd'), '助手与主监护均已退出，由第三进程救援')
    recover(run,root=root)
    return True


def main(run):
    from fault_guard import ROOT, ProcessRef, GUARD_BUILD, read, rescue
    from single_instance import SingleInstance
    mutex=SingleInstance(folder(ROOT,run))
    if not mutex.acquire():return
    location=folder(ROOT,run)
    try:
        record=read(location/'arm.json')
        if record.get('run_id')!=run or record.get('build')!=GUARD_BUILD:return
        process=ProcessRef(os.getpid())
        try:created=process.created
        finally:process.close()
        parent=ProcessRef(os.getppid())
        try:parent_created=parent.created
        finally:parent.close()
        write_json(location/'status.json',{'run_id':run,'build':GUARD_BUILD,
            'pid':os.getpid(),'process_created':created,'parent_pid':os.getppid(),
            'parent_created':parent_created,'state':'armed'})
        while True:
            try:
                if tick(ROOT,record,ProcessRef,rescue):return
            except Exception as exc:
                write_json(location/'error.json',{'at':time.time(),'error':repr(exc)})
            time.sleep(.2)
    finally:mutex.close()


if __name__=='__main__':main(sys.argv[1])
