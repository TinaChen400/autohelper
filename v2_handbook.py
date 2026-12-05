"""Local, append-only failure/success journal for the isolated v2 branch."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,threading,traceback

ROOT=Path(__file__).resolve().parent
LOCK=threading.RLock()
def record(event,*,folder=None,identity=(),stage=None,error=None,**fields):
    row={'at':datetime.now(timezone.utc).isoformat(),'event':event,'stage':stage,
         'identity':dict(identity or ()),'error':str(error) if error else None,**fields}
    if error:
        row['failure_signature']=hashlib.sha256((str(stage)+':'+str(error)).encode()).hexdigest()[:20]
    directory=ROOT/'docs/task_type_handbook/v2_runtime';directory.mkdir(parents=True,exist_ok=True)
    with LOCK:
        paths=[directory/'events.jsonl']
        if folder:paths.append(Path(folder)/'v2_events.jsonl')
        for path in paths:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
    return row

def exception(event,exc,**fields):
    return record(event,error=exc,traceback=''.join(traceback.format_exception(type(exc),exc,exc.__traceback__)),**fields)
