"""Frozen intervention checks with labels withheld from model requests."""
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.independent_conversation_assessment import assess,resolve,implementation_fingerprint,MODELS
from audio_lab.local_reasoner import request

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--with-context',action='store_true');args=parser.parse_args()
 folder=ROOT/'artifacts/quality_controls_v1'
 manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
 evidence_path=(ROOT/'artifacts/independent_assessment_audit/control_context_evidence.json' if args.with_context else folder/'acoustic_evidence.json')
 e=json.loads(evidence_path.read_text(encoding='utf-8'))
 out=ROOT/'artifacts/independent_assessment_audit'/('controls_with_context.json' if args.with_context else 'controls.json')
 installed={row['name']:row['digest'] for row in request('/api/tags')['models']}
 report={'scope':'controlled_interventions_not_human_preference_accuracy','rows':[],'models':MODELS,
     'implementation_sha256':implementation_fingerprint(),
     'model_digests':{model:installed[model] for model in set(MODELS.values())}};start=time.monotonic()
 try:
  for criterion in MODELS:
   for case in manifest['cases']:
    damaged=case['targets'][criterion]
    clips=[case['clips'][kind] for kind in ('clean',damaged)]
    for clip in clips:
     if hashlib.sha256(Path(clip['path']).read_bytes()).hexdigest()!=e['audio_sha256'][clip['key']]:raise RuntimeError('Control audio mismatch')
    a,b=[assess(e,clip['key'],criterion) for clip in clips]
    choice=resolve(a,b)
    report['rows'].append({'case':case['id'],'criterion':criterion,'judgment':choice,'expected':'A',
        'passed':choice=='A','assessments':[a,b]})
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(case['id'],criterion,choice,a['score'],b['score'],flush=True)
   request('/api/generate',{'model':MODELS[criterion],'stream':False,'keep_alive':0})
 finally:
  for model in set(MODELS.values()):request('/api/generate',{'model':model,'stream':False,'keep_alive':0})
 report.update(elapsed_seconds=time.monotonic()-start,passed=sum(row['passed'] for row in report['rows']),total=len(report['rows']))
 out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
