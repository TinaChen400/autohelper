"""Small, role-specific audio comparisons grounded in full-recording windows."""
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[0]))
sys.path.insert(0,str(ROOT/'omni_legacy_runtime'))
from model_process import configure_headless_model_errors
configure_headless_model_errors()
from audio_lab.conversation_judge import audio_input
from audio_lab.conversation_review import AudioReviewer,parse_choice
from audio_lab.source_activity import speech_evidence


def main(folder,device='cuda'):
    folder=Path(folder);evidence=json.loads((folder/'reference_similarity_evidence.json').read_text())
    from audio_lab.reference_decision import reference_names
    names=reference_names(folder)
    audios={n:audio_input(folder/(n+'.wav')) for n in (*names,'A','B')}
    engine=AudioReviewer(folder/'role_model',evidence_first=False,**({'device':'cpu','model_name':'3b'} if device=='cpu' else {}));checks=[]
    for role in range(1,len(names)+1):
        reference=audios['Reference'+str(role)]
        regions=speech_evidence(reference)['regions']
        reference=reference[round(max(0,regions[0]['start']-1)*16000):round(min(len(reference)/16000,regions[-1]['end']+1)*16000)]
        clips={};bounds={}
        for name in ('A','B'):
            rows=[r for r in evidence['conversations'][name]['windows'] if r['closest_reference']==role]
            if not rows:raise RuntimeError('No voiced excerpts for reference role '+str(role))
            selected=[rows[i] for i in (0,len(rows)//2,len(rows)-1)]
            bounds[name]=[[r['start'],r['end']] for r in selected]
            clips[name]=np.concatenate([audios[name][round(r['start']*16000):round(r['end']*16000)] for r in selected])
        for order in (('A','B'),('B','A')):
            from audio_lab.durable_io import write_json
            write_json(folder/'analysis_progress.json',{'phase':'reference_identity_review',
                'device':device,'speaker':role,'order':list(order),'completed_checks':len(checks)})
            print('Reviewing speaker '+str(role)+' '+''.join(order)+' on '+device,flush=True)
            raw=engine.ask('speaker_'+str(role)+'_'+''.join(order),[reference,clips[order[0]],clips[order[1]]],
                'Recording A is a reference voice. Recordings B and C are excerpts of the corresponding speaker in two dialogues. '
                'Which sounds more like the SAME reference speaker? Compare voice identity and timbre, ignoring emotion and acting. '
                'Excerpt cuts are intentional. Options: B, C, Unknown. Give CHOICE first.')
            choice=parse_choice(raw,('B','C','Unknown'))
            mapped=order[0] if choice=='B' else order[1] if choice=='C' else 'Unknown'
            checks.append({'speaker':role,'order':order,'judgment':mapped,'evidence':raw,'bounds':bounds})
            (folder/'reference_role_review.json').write_text(json.dumps({'checks':checks,'submitted':False},ensure_ascii=False,indent=2),encoding='utf-8')
    choices=[r['judgment'] for r in checks]
    result={'judgment':choices[0] if choices and len(set(choices))==1 else 'Unknown','checks':checks,'submitted':False,'device':device,
            'scope':'role_specific_excerpts; full-recording numerical evidence stored separately'}
    (folder/'reference_role_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('folder');parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=parser.parse_args()
    if args.device=='cpu':
        from filelock import FileLock
        from audio_lab.durable_io import write_json
        write_json(Path(args.folder)/'analysis_progress.json',{'phase':'reference_waiting_for_cpu','device':'cpu'})
        with FileLock(str(ROOT.parent/'artifacts/cpu_audio_inference.lock'),timeout=1200):
            main(args.folder,args.device)
    else:main(args.folder,args.device)
