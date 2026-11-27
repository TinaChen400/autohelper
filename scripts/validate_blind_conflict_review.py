"""Saved-audio evaluation; never operates the website or overwrites originals."""
import hashlib,json,sys,time,wave
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.blind_conflict_review import adjudicate
from audio_lab.local_reasoner import request,KEYS,MODEL
from audio_lab.durable_io import write_json


def main():
    out=ROOT/'artifacts/blind_conflict_validation';out.mkdir(parents=True,exist_ok=True)
    folders=[]
    for p in sorted((ROOT/'artifacts/conversation_auto').glob('20261111_*')):
        if all((p/n).exists() for n in ('submit_attempt.json','reasoning_AB.json','reasoning_BA.json','acoustic_evidence.json','A.wav','B.wav')):
            folders.append(p)
    rows=[]
    for index,p in enumerate(folders[-12:]):
        start=time.monotonic()
        e=json.loads((p/'acoustic_evidence.json').read_text(encoding='utf-8'));e['durations']={}
        for name in ('A','B'):
            digest=hashlib.sha256((p/(name+'.wav')).read_bytes()).hexdigest()
            if digest!=e['audio_sha256'][name]:raise RuntimeError('Saved audio hash mismatch: '+str(p))
            with wave.open(str(p/(name+'.wav'))) as audio:e['durations'][name]=audio.getnframes()/audio.getframerate()
        ab=json.loads((p/'reasoning_AB.json').read_text(encoding='utf-8'))['judgments']
        ba=json.loads((p/'reasoning_BA.json').read_text(encoding='utf-8'))['judgments']
        pending=[k for k in KEYS if ab[k]['judgment']!={'A':'B','B':'A'}.get(ba[k]['judgment'],ba[k]['judgment'])
                 or ab[k]['judgment']=='Unknown' or any(v[k]['uncertainty']=='high' for v in (ab,ba))]
        result=adjudicate(e,pending)
        final={k:result['judgments'][k]['judgment'] if k in pending else ab[k]['judgment'] for k in KEYS}
        row={'folder':p.name,'audio_hashes_verified':True,'conflicts':pending,
             'old_first_pass':{k:ab[k]['judgment'] for k in KEYS},'new_final':final,'review':result}
        if pending and index in (0,4,8,11):
            swapped=adjudicate(e,pending,names=('B','A'))
            row['swap_checks']={k:result['judgments'][k]['judgment']=={'A':'B','B':'A'}.get(
                swapped['judgments'][k]['judgment'],swapped['judgments'][k]['judgment']) for k in pending}
            row['swapped_review']=swapped
        if index in (0,4,8):
            identical=adjudicate(e,KEYS,names=('A','A'))
            row['identical_recording_control']=identical
            row['identical_control_passed']=all(v['judgment'] not in ('A','B') for v in identical['judgments'].values())
        row['elapsed_seconds']=round(time.monotonic()-start,3);rows.append(row)
        write_json(out/'report.json',{'rows':rows,'human_accuracy_measured':False,'website_operated':False})
        print(p.name,'conflicts',pending,'new',final,'seconds',row['elapsed_seconds'],flush=True)
    request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False})


if __name__=='__main__':main()
