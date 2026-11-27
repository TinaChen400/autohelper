"""Compare supplied reference voices with two complete conversations locally."""
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.conversation_judge import audio_input
from audio_lab.conversation_review import AudioReviewer,parse_choice


def review(folder,focused=False):
    folder=Path(folder);names=('Reference1','Reference2','A','B')
    paths={n:folder/(n+'.wav') for n in names}
    hashes={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in paths.items()}
    audio={n:audio_input(p) for n,p in paths.items()}
    bounds={}
    if focused:
        import numpy as np
        from audio_lab.source_activity import speech_evidence
        evidence=json.loads((folder/'reference_similarity_evidence.json').read_text())
        for name in ('Reference1','Reference2'):
            regions=speech_evidence(audio[name])['regions']
            if not regions:raise RuntimeError('No speech in reference')
            left=max(0,regions[0]['start']-1);right=min(len(audio[name])/16000,regions[-1]['end']+1)
            bounds[name]=[[left,right]];audio[name]=audio[name][round(left*16000):round(right*16000)]
        for name in ('A','B'):
            rows=evidence['conversations'][name]['windows'];selected=[]
            for role in (1,2):
                candidates=[r for r in rows if r['closest_reference']==role]
                if len(candidates)<3:raise RuntimeError('Insufficient role coverage')
                selected.extend(candidates[i] for i in (0,len(candidates)//2,len(candidates)-1))
            selected.sort(key=lambda r:r['start']);bounds[name]=[[r['start'],r['end']] for r in selected]
            audio[name]=np.concatenate([audio[name][round(r['start']*16000):round(r['end']*16000)] for r in selected])
        (folder/'focused_audio_bounds.json').write_text(json.dumps(bounds,indent=2))
    engine=AudioReviewer(folder/'reference_model',evidence_first=True)
    prompt=('Recording A is the Speaker 1 reference voice. Recording B is the Speaker 2 reference voice. '
            'Recordings C and D each contain those two roles in a full dialogue. '
            'Compare BOTH speakers against their own supplied reference, across the entire dialogue. '
            'Which dialogue better preserves the same recognizable voice for each role on every turn? '
            'Emotion, energy and delivery may change without changing the speaker. '
            'Ignore audio quality, acting preference, pronunciation and conversation naturalness. '
            'Do not identify a real person or infer human/AI origin. Choose C or D only when supported '
            'by audible reference-voice similarities and stability; otherwise Unknown. Options: C, D, Unknown.')
    if focused:prompt+=' C and D are concatenated excerpts from the beginning, middle and end of each estimated speaker role. Do not treat excerpt cuts as speaker instability. Limit conclusions to these audible excerpts; full-recording speaker similarity is analyzed separately.'
    results=[]
    for order in (('A','B'),('B','A')):
        raw=engine.ask('reference_match_'+''.join(order),
                       [audio['Reference1'],audio['Reference2'],audio[order[0]],audio[order[1]]],prompt)
        choice=parse_choice(raw,('C','D','Unknown'))
        mapped=order[0] if choice=='C' else order[1] if choice=='D' else 'Unknown'
        results.append({'order':order,'choice':mapped,'evidence':raw})
        (folder/'reference_comparison_progress.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    judgment=results[0]['choice'] if results[0]['choice']==results[1]['choice'] else 'Unknown'
    unchanged=all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[n] for n,p in paths.items())
    if not unchanged:raise RuntimeError('Input recordings changed during review')
    result={'mode':'two_speaker_reference_persona','criterion':'Persona Likeness','judgment':judgment,
            'audio_sha256':hashes,'audio_seconds':{n:len(a)/16000 for n,a in audio.items()},
            'order_checks':results,'sources_unchanged':True,'submitted':False,
            'scope':'focused_excerpts_plus_separate_full_recording_similarity' if focused else 'full_recordings',
            'excerpt_bounds_seconds':bounds}
    (folder/'reference_voice_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True),flush=True)
    return result


if __name__=='__main__':
    if '--legacy' in sys.argv:sys.path.insert(0,str(Path(__file__).resolve().parent/'omni_legacy_runtime'))
    review(Path(sys.argv[1]),focused='--focused' in sys.argv)
