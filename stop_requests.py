"""Per-run durable stop intents: one global status file cannot lose them."""
import hashlib
import json
from pathlib import Path
import time
from audio_lab.durable_io import write_json


def queue_stop(root,run_id,hwnd,reason):
    folder=Path(root)/'artifacts/stop_requests';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(hashlib.sha256(run_id.encode()).hexdigest()+'.json')
    if not path.exists():
        write_json(path,{'id':run_id,'run_id':run_id,'hwnd':hwnd,'reason':reason,'queued_epoch':time.time()})
    return path


def pending(root):
    for path in sorted((Path(root)/'artifacts/stop_requests').glob('*.json')):
        try:request=json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        if request.get('run_id') and not request.get('resolved'):yield path,request


def resolve(path,result):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    write_json(path,{**data,'resolved':True,'result':result,'resolved_epoch':time.time()})
