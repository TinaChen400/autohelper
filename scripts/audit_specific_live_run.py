"""Summarize genuine submissions and comment evidence, without counting tests."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FIRST='20261112_180804_521354'


def read(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def main():
    rows=[]
    for folder in sorted((ROOT/'artifacts/conversation_auto').glob('20261112_*')):
        if folder.name<FIRST:continue
        submission=read(folder/'submit_attempt.json');rationale=read(folder/'overall_rationale.json')
        replay=read(folder/'replay_progress.json');result=read(folder/'conversation_review.json')
        evidence=read(folder/'rationale_phrase_review.json');localized=read(folder/'rationale_local_evidence.json')
        hashes=result.get('audio_sha256');text=rationale.get('text','')
        phrase=any(o.get('phrase') and o['phrase'] in text and o.get('word','').rstrip('?') in text
                   for o in evidence.get('observations',[])) and evidence.get('audio_sha256')==hashes
        temporal=bool(localized.get('text')==text and text and localized.get('audio_sha256')==hashes)
        phases=[json.loads(line) for line in (folder/'phase_timing.jsonl').read_text(encoding='utf-8').splitlines()] if (folder/'phase_timing.jsonl').exists() else []
        rows.append({'folder':str(folder),'identity':read(folder/'identity.json'),
            'automatic_submit_confirmed':submission.get('outcome')=='confirmed_new_question',
            'next_question':submission.get('next_question'),'rationale':text,
            'rationale_verified':rationale.get('state')=='filled_verified',
            'specific_phrase_evidence':bool(phrase),'specific_time_evidence':temporal,
            'generic_comment_requires_improvement':bool(text and not (phrase or temporal)),
            'verified_short_replays':[(r['player'],r.get('verified_end')) for r in replay.get('completed',[])],
            'pipeline_timing':read(folder/'pipeline_timing.json'),'phases':phases,
            'phrase_analysis_unavailable':read(folder/'rationale_phrase_review_unavailable.json')})
    path=ROOT/'artifacts/nov12_specific_live_acceptance.json'
    path.write_text(json.dumps({'real_online_runs':rows,
        'automatic_submissions':sum(r['automatic_submit_confirmed'] for r in rows),
        'specific_phrase_comments':sum(r['specific_phrase_evidence'] for r in rows),
        'claim':'A completed workflow is not proof of detailed or accurate rationale.'},ensure_ascii=False,indent=2),encoding='utf-8')
    print(path)
    for r in rows:print(json.dumps({k:r[k] for k in ('identity','automatic_submit_confirmed','specific_phrase_evidence','specific_time_evidence','rationale')},ensure_ascii=False))


if __name__=='__main__':main()
