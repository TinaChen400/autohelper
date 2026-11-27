"""Check separated criteria on preserved, hash-verified audio interventions."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.criterion_evidence import payload
from audio_lab.local_reasoner import compare,request,MODEL


def main():
    root=ROOT/'artifacts/quality_controls_v1'
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    evidence=json.loads((ROOT/'artifacts/independent_assessment_audit/control_context_evidence.json').read_text(encoding='utf-8'))
    case=manifest['cases'][0];rows=[]
    try:
        for criterion,kind in case['targets'].items():
            clips=[case['clips'][k] for k in ('clean',kind)]
            for clip in clips:
                if hashlib.sha256(Path(clip['path']).read_bytes()).hexdigest()!=evidence['audio_sha256'][clip['key']]:raise ValueError('Preserved control audio changed')
            names=tuple(c['key'] for c in clips)
            forward=compare(payload(evidence,names,criterion),criteria=(criterion,),keep_alive='5m',thinking=False)
            reverse=compare(payload(evidence,tuple(reversed(names)),criterion),criteria=(criterion,),keep_alive='5m',thinking=False)
            a=forward['judgments'][criterion]['judgment'];b=reverse['judgments'][criterion]['judgment']
            rows.append({'criterion':criterion,'forward':a,'reverse':b,'known_intervention':kind,
                'passed':a=='A' and b=='B','raw_forward':forward,'raw_reverse':reverse})
            print(json.dumps({k:rows[-1][k] for k in ('criterion','forward','reverse','passed')}),flush=True)
    finally:request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False})
    (ROOT/'artifacts/criterion_bias_validation/intervention_controls.json').write_text(json.dumps(
        {'rows':rows,'all_passed':all(r['passed'] for r in rows),'human_accuracy_established':False,'online_tasks_operated':False},ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
