"""Read-only record of the user-authorized evening live run."""
import json,time,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FIRST='20261112_214809_547188'
DEADLINE=datetime.datetime(2026,11,12,23,50,tzinfo=datetime.timezone.utc).timestamp()
def read(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}
def snapshot():
    rows=[]
    for p in sorted((ROOT/'artifacts/conversation_auto').glob('20261112_*')):
        if p.name<FIRST:continue
        s=read(p/'submit_attempt.json');c=read(p/'grounded_comment.json')
        rows.append({'folder':p.name,'identity':read(p/'identity.json'),
            'submitted':s.get('outcome')=='confirmed_new_question','next':s.get('next_question'),
            'comment':c.get('text'),'comment_identity':c.get('question_identity'),
            'rationale_state':read(p/'overall_rationale.json').get('state'),
            'failure':read(p/'failure.json'),'timing':read(p/'pipeline_timing.json'),
            'manual':read(p/'manual_comment_handoff.json')})
    r=read(ROOT/'artifacts/assistant_runtime_status.json')
    data={'deadline_utc':'2026-11-12T23:50:00Z','seconds_left':round(DEADLINE-time.time()),
        'automatic_submissions':sum(x['submitted'] for x in rows),'rows':rows,
        'running':r.get('running'),'status':r.get('status'),'pid':r.get('pid'),
        'stop_reason':r.get('stop_reason'),'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (ROOT/'artifacts/evening_live_session.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    return data
if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');previous=None
    while True:
        s=snapshot();key=(s['automatic_submissions'],s['running'],s['status'])
        if key!=previous:
            print(json.dumps({k:v for k,v in s.items() if k!='rows'},ensure_ascii=False),flush=True);previous=key
        if s['seconds_left']<=0:break
        time.sleep(5)
