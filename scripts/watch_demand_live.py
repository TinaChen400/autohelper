"""Read-only progress for the demand-replay live acceptance session."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FIRST='20261112_194852_429287'


def read(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def snapshot():
    rows=[]
    for folder in sorted((ROOT/'artifacts/conversation_auto').glob('20261112_*')):
        if folder.name<FIRST:continue
        submission=read(folder/'submit_attempt.json');comment=read(folder/'grounded_comment.json')
        replay=read(folder/'replay_progress.json');plan=read(folder/'listening_plan.json')
        rationale=read(folder/'overall_rationale.json');review=read(folder/'conversation_review.json')
        rows.append({'folder':folder.name,'identity':read(folder/'identity.json'),
            'submitted':submission.get('outcome')=='confirmed_new_question','next':submission.get('next_question'),
            'comment':comment.get('text'),'phrase':comment.get('phrase'),
            'comment_scope_matches':bool(comment and comment.get('question_identity')==read(folder/'identity.json') and comment.get('audio_sha256')==review.get('audio_sha256')),
            'comment_readback':rationale.get('state')=='filled_verified',
            'base_replays':plan.get('base_actions'),'verified_optional_replays':len(replay.get('completed',[])),
            'model_timing':read(folder/'pipeline_timing.json')})
    status=read(ROOT/'artifacts/assistant_runtime_status.json')
    data={'rows':rows,'automatic_submissions':sum(r['submitted'] for r in rows),
          'running':status.get('running'),'status':status.get('status'),'pid':status.get('pid')}
    (ROOT/'artifacts/demand_live_acceptance.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    return data


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    previous=None
    while True:
        state=snapshot();status=state.get('status') or ''
        key=(state['automatic_submissions'],len(state['rows']),status.split(' · ')[0] if status.startswith('录音 ') else status)
        if key!=previous:
            print(json.dumps(state,ensure_ascii=False),flush=True);previous=key
        if state['automatic_submissions']>=3 or state.get('running') is False:break
        time.sleep(2)
