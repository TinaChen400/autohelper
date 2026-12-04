"""Reconcile only a pinned, exited assistant's stale status; no process termination."""
import hashlib,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    from fault_guard import ProcessRef,read
    from audio_lab.durable_io import write_json
    path=ROOT/'artifacts/assistant_runtime_status.json';raw=path.read_bytes();status=json.loads(raw)
    guard=read(ROOT/'artifacts/fault_guard/status.json');watch=read(ROOT/'artifacts/fault_guard/watch.json')
    if guard.get('state')!='idle' or guard.get('active') or watch.get('active') or watch.get('pending_incident'):
        raise RuntimeError('Guardian not proven idle; nothing changed')
    process=ProcessRef(status['pid'])
    try:state=process.state(status['process_created'])
    finally:process.close()
    if state!='gone':raise RuntimeError('Published process not proven exited; nothing changed')
    if path.read_bytes()!=raw:raise RuntimeError('Runtime publication changed')
    backup=Path(__file__).resolve().parent/'orphan_runtime_before.json'
    if backup.exists():raise RuntimeError('One-time backup already exists')
    backup.write_bytes(raw)
    status.update(running=False,cancel_requested=True,analysis_active=False,answer_worker=None,
        submit_pending=False,capture_pending=False,review_pending=False,
        updated_at=datetime.now(timezone.utc).isoformat(),heartbeat_epoch=time.time(),
        stop_reason='Previous pinned process exited; stale state reconciled. Previous recording remains incomplete.',
        status='Previous process exited; ready to start the current new question.')
    if path.read_bytes()!=raw:raise RuntimeError('Runtime publication changed; no state written')
    write_json(path,status)
    write_json(Path(__file__).resolve().parent/'orphan_runtime_repair.json',{
        'old_pid':status['pid'],'old_run_id':status['run_id'],'pinned_process_state':state,
        'previous_sha256':hashlib.sha256(raw).hexdigest(),'guardian_idle':True,
        'original_source_modified':False,'recordings_modified':False})
    print('Exited-process state reconciled; no process terminated or recording changed.')


if __name__=='__main__':main()
