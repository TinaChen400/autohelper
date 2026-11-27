"""Known interventions supplement (not replace) real human preference labels."""
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.blind_conflict_review import adjudicate
from audio_lab.local_reasoner import KEYS,request,MODEL
from audio_lab.durable_io import write_json


def main():
    e=json.loads((ROOT/'artifacts/independent_assessment_audit/control_context_evidence.json').read_text(encoding='utf-8'))
    manifest=json.loads((ROOT/'artifacts/quality_controls_v1/manifest.json').read_text(encoding='utf-8'))
    rows=[]
    for case in manifest['cases']:
        for key in KEYS:
            names=tuple(case['clips'][kind]['key'] for kind in ('clean',case['targets'][key]))
            for kind in ('clean',case['targets'][key]):
                clip=case['clips'][kind]
                if hashlib.sha256(Path(clip['path']).read_bytes()).hexdigest()!=e['audio_sha256'][clip['key']]:raise RuntimeError('Control hash mismatch')
            start=time.monotonic();r=adjudicate(e,(key,),names=names)
            choice=r['judgments'][key]['judgment']
            rows.append({'case':case['id'],'criterion':key,'expected':'A','judgment':choice,
                'passed':choice=='A','review':r,'seconds':round(time.monotonic()-start,3)})
            write_json(ROOT/'artifacts/blind_conflict_validation/controls.json',{'scope':'known_degradations_not_human_preference_accuracy','rows':rows})
            print(case['id'],key,choice,'scores',[a['scores'][key]['score'] for a in r['assessments'].values()],flush=True)
    request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False})


if __name__=='__main__':main()
