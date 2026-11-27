"""Fresh frozen-control evaluation, local installed model, no UI or label leakage."""
import hashlib,json,sys,time
from pathlib import Path
from audio_lab.local_reasoner import compare,request,MODEL
from audio_lab.conversation_evidence import note
from audio_lab.grounded_refinement import relations
from audio_lab.durable_io import write_json

def main():
 root=Path(__file__).resolve().parent;source=root/'artifacts/quality_controls_v1'
 out=root/'artifacts'/('quality_integration_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
 print(str(out),flush=True)
 manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
 evidence=json.loads((source/'acoustic_evidence.json').read_text(encoding='utf-8'))
 from audio_lab.local_service import ensure_service
 ensure_service(root)
 report={'model':MODEL,'scope':'controlled_degradations_not_human_preference_accuracy','pairs':[],
         'original_reference_audio_used':False,'recorded_operator_choices_used':False,'local_only':True,
         'fresh_requests':True,'evidence_sha256':hashlib.sha256((source/'acoustic_evidence.json').read_bytes()).hexdigest()}
 started=time.monotonic()
 try:
  for case in manifest['cases']:
   for clip in case['clips'].values():
    digest=hashlib.sha256(Path(clip['path']).read_bytes()).hexdigest()
    if digest!=clip['sha256'] or digest!=evidence['audio_sha256'][clip['key']]:raise RuntimeError('Frozen control hash mismatch')
   # Batch criteria only when they use exactly the same pair of audio files.
   grouped={}
   for criterion,kind in case['targets'].items():grouped.setdefault(kind,[]).append(criterion)
   for kind,criteria in grouped.items():
    clean=case['clips']['clean']['key'];damaged=case['clips'][kind]['key'];orders={}
    for order,names in [('clean_first',(clean,damaged)),('clean_second',(damaged,clean))]:
     payload={'measured_audio_evidence':note(evidence,names),'machine_checked_numeric_relations':relations(evidence,names)}
     result=compare(payload,criteria=tuple(criteria),keep_alive='5m')
     orders[order]=result
     print(case['id'],kind,order,{k:v['judgment'] for k,v in result['judgments'].items()},flush=True)
    for criterion in criteria:
     row={'conversation':case['id'],'criterion':criterion,'orders':{}}
     for order,expected in [('clean_first','A'),('clean_second','B')]:
      value=orders[order];choice=value['judgments'][criterion]['judgment']
      row['orders'][order]={'choice':choice,'expected':expected,'passed':choice==expected,'result':value}
     row['passed']=all(r['passed'] for r in row['orders'].values());report['pairs'].append(row)
    write_json(out/'benchmark_report.json',report)
 finally:
  request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False})
 report.update(total_pairs=len(report['pairs']),correct_pairs=sum(p['passed'] for p in report['pairs']),elapsed=time.monotonic()-started)
 write_json(out/'benchmark_report.json',report)
 print(json.dumps({k:v for k,v in report.items() if k!='pairs'}),flush=True)
if __name__=='__main__':main()
