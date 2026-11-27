"""Read-only monitor: counts confirmed next-page events, never sends input."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--first-session',type=Path,required=True)
    parser.add_argument('--target',type=int,default=30)
    parser.add_argument('--resume-report',action='store_true')
    args=parser.parse_args()
    sessions={str(args.first_session.resolve())}
    output=ROOT/'artifacts/legacy_batch_30_20261030.json'
    if args.resume_report:
        for item in read(output).get('questions',[]):sessions.update(item.get('sessions',[]))
    previous=None;last_notice=0;started=time.time()
    while True:
        status=read(ROOT/'artifacts/assistant_runtime_status.json')
        if status.get('run_id')==args.run_id and status.get('session'):sessions.add(status['session'])
        questions={}
        for folder in sessions:
            try:lines=(Path(folder)/'events.jsonl').read_text(encoding='utf-8').splitlines()
            except OSError:continue
            for line in lines:
                try:event=json.loads(line)
                except ValueError:continue
                task=event.get('task_id')
                if not task:continue
                item=questions.setdefault(task,{'task_id':task,'sessions':[],'events':[]})
                if folder not in item['sessions']:item['sessions'].append(folder)
                if event['event'] in ('capture_validation_passed','analysis_completed','auto_submit_clicked','justification_review_wait','justification_confirm_clicked','next_question_ready','recovery_exhausted'):
                    key=(event['event'],event.get('time'))
                    if key not in item['events']:item['events'].append(key)
                if event['event']=='next_question_ready':item['completed_at']=event.get('time')
        annotations=read(ROOT/'artifacts/legacy_batch_30_annotations.json')
        for task,item in questions.items():
            names={event[0] for event in item['events']}
            item['annotation']=annotations.get(task,{})
            item['automatic_pass']=('completed_at' in item and 'auto_submit_clicked' in names
                and ('justification_review_wait' not in names or 'justification_confirm_clicked' in names)
                and item['annotation'].get('automatic_pass') is not False)
        completed=sum(item['automatic_pass'] for item in questions.values())
        phase=(status.get('progress') or {}).get('phase')
        state='limit_reached' if completed>=args.target else 'running'
        if status.get('run_id')!=args.run_id:state='run_changed'
        elif not status.get('running'):state='stopped'
        snapshot={'target':args.target,'completed':completed,'count_basis':'confirmed_automatic_only',
                  'submitted_including_manual':sum('completed_at' in item for item in questions.values()),
                  'state':state,'run_id':args.run_id,
                  'updated_at':datetime.now(timezone.utc).isoformat(),'started_epoch':started,
                  'current_sequence':status.get('question_sequence'),'phase':phase,
                  'status':status.get('status'),'stop_reason':status.get('stop_reason'),
                  'questions':list(questions.values()),'monitor_sends_input':False}
        output.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')
        signature=(completed,status.get('question_sequence'),phase,state,status.get('stop_reason'))
        if signature!=previous or time.time()-last_notice>=20:
            print(json.dumps({k:snapshot[k] for k in ('completed','target','current_sequence','phase','state','status','stop_reason')},ensure_ascii=False),flush=True)
            previous=signature;last_notice=time.time()
        if state!='running':return 0 if state=='limit_reached' else 2
        time.sleep(2)


if __name__=='__main__':raise SystemExit(main())
