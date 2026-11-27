"""Fence historical timer requests before a user-confirmed new round."""
import json
from pathlib import Path

from timer_handover import paths, request_takeover


def fence_previous_rounds(root, extra=()):
    from fault_guard import read, ProcessRef
    from stop_requests import pending
    from timer_sentinel import armed_runs
    root=Path(root)
    runs=set(filter(None,extra)) | set(armed_runs(root))
    runs.update(item['run_id'] for _,item in pending(root))
    for name in ('timer_stop_status.json','timer_check_request.json','assistant_runtime_status.json'):
        runs.add(read(root/'artifacts'/name).get('run_id'))
    for name in ('watch.json','status.json'):
        data=read(root/'artifacts/fault_guard'/name)
        for owner in (data.get('active'),(data.get('pending_incident') or {}).get('assistant')):
            if owner:runs.add(owner.get('run_id'))
    runs.discard(None);runs.discard('')
    for run in sorted(runs):
        result=request_takeover(root,run)
        if result['state'] in ('manual','confirmed'):continue
        if result['state']=='failed':
            claim_path,result_path=paths(root,run)
            try:
                saved=json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else {}
                if saved.get('state')=='failed' and not saved.get('interrupted'):continue
                metadata=json.loads(claim_path.read_text(encoding='ascii'))
                if not metadata.get('process_created'):return False,run
                process=ProcessRef(metadata['pid'])
                try:gone=process.state(metadata['process_created'])=='gone'
                finally:process.close()
                if gone:continue
            except (OSError,ValueError,KeyError,TypeError):pass
        return False,run
    return True,sorted(runs)
