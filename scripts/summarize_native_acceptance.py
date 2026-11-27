"""Summarize real saved evidence; no UI, audio playback, or model calls."""
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/real_archive_acceptance'

def lines(path):
    if not path.exists():return []
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]

def main():
    runs=[]
    names=list(dict.fromkeys(['20261112_131915_185262','20261112_133512_037579','20261112_133914_222178']+
        [p.name for p in sorted((ROOT/'artifacts/conversation_auto').iterdir()) if p.is_dir()][-2:]))
    for name in names:
        p=ROOT/'artifacts/conversation_auto'/name
        journal=lines(p/'playback_journal.jsonl')
        row={'folder':str(p),'phases':lines(p/'phase_timing.jsonl'),
             'supplement_rounds':lines(p/'player_supplement_scans.jsonl'),
             'observations':len(journal),'observation_sources':dict(Counter(x.get('timer_source','unknown') for x in journal)),
             'exact_pixel_cache_hits':sum(x.get('unchanged_pixels_cache_hit',False) for x in journal)}
        for f in ('pipeline_timing.json','form_prefetch.json','form_prefetch_reuse.json','submit_attempt.json','A_restored.json','restored_evidence.json','overall_rationale.json'):
            if (p/f).exists():row[f]=json.loads((p/f).read_text(encoding='utf-8'))
        for player in ('A','B'):
            f=p/(player+'_playback.json')
            if f.exists():
                raw=json.loads(f.read_text(encoding='utf-8'))
                row[player+'_playback']={k:v for k,v in raw.items() if k!='readings'}
        runs.append(row)
    evidence={'live_runs':runs,'offline':{}}
    for key,file in [('players','player_validation.json'),('forms','form_validation.json'),('audio','audio_validation.json')]:
        evidence['offline'][key]=json.loads((OUT/file).read_text(encoding='utf-8'))
    evidence['offline']['continuous']=json.loads((ROOT/'artifacts/detailed_continuous_replay/report.json').read_text(encoding='utf-8'))
    evidence['limits']=['Restored recordings are explicitly identified; runs are not represented as uninterrupted fresh captures.',
        'Held-out video clicks validate original control locations, not counterfactual browser reactions.',
        'Mathematical image scaling is not actual browser zoom or font-family coverage.',
        'Audio integrity does not establish human preference judgment accuracy.']
    (OUT/'native_acceptance_summary.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps([{k:v for k,v in r.items() if k in ('folder','observations','observation_sources','submit_attempt.json','pipeline_timing.json')} for r in runs],ensure_ascii=False,indent=2))

if __name__=='__main__':main()
