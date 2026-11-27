"""Held-out synthetic dialogue intervention checks, never claimed human accuracy."""
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.local_reasoner import compare,request,MODEL
from audio_lab.conversation_evidence import note
from audio_lab.durable_io import write_json
from audio_lab.benchmark_provenance import provenance,can_reuse

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'artifacts/quality_controls_v1'
manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
evidence=json.loads((folder/'acoustic_evidence.json').read_text(encoding='utf-8'))
for case in manifest['cases']:
    for clip in case['clips'].values():
        actual=hashlib.sha256(Path(clip['path']).read_bytes()).hexdigest()
        if actual!=clip['sha256'] or evidence['audio_sha256'].get(clip['key'])!=actual:
            raise RuntimeError('Benchmark evidence does not match frozen audio')
report={'scope':'heldout_controlled_degradations_not_human_preference_accuracy','model':MODEL,'pairs':[],
    'distinct_conversations':len(manifest['cases']),'original_reference_audio_used':False,
    'recorded_operator_choices_used':False,'local_only':True,
    'prompt_sha256':hashlib.sha256((ROOT/'audio_lab/local_reasoner.py').read_bytes()).hexdigest()}
digest=next(row['digest'] for row in request('/api/tags',timeout=8)['models'] if row['name']==MODEL)
report['provenance']=provenance(ROOT,digest)
previous_path=folder/'benchmark_report.json'
if previous_path.exists():
    previous=json.loads(previous_path.read_text(encoding='utf-8'))
    if can_reuse(previous,report['provenance']):
        report['pairs']=previous.get('pairs',[])
        report['reused_successful_requests_from_implementation']=previous.get('prompt_sha256')
        report['cache_scope']='Only requests with identical model, code, evidence, and control-manifest hashes.'
    else:
        report['cache_rejected']='Missing or changed code/evidence/model/control provenance; all pairs require fresh evaluation.'
completed={(row['conversation'],row['criterion']) for row in report['pairs']}
try:
    for case in manifest['cases']:
        required={clip['key'] for clip in case['clips'].values()}
        deadline=time.monotonic()+900
        while not required<=set(evidence.get('utmos',{})) or not required<=set(evidence.get('quality',{})):
            if time.monotonic()>deadline:raise RuntimeError('Timed out waiting for frozen case acoustic evidence')
            time.sleep(.5)
            evidence=json.loads((folder/'acoustic_evidence.json').read_text(encoding='utf-8'))
        if hashlib.sha256((ROOT/'audio_lab/local_reasoner.py').read_bytes()).hexdigest()!=report['prompt_sha256']:
            raise RuntimeError('Reasoning implementation changed during held-out testing')
        clean=case['clips']['clean']['key']
        for criterion,kind in case['targets'].items():
            if (case['id'],criterion) in completed:continue
            damaged=case['clips'][kind]['key'];row={'conversation':case['id'],'criterion':criterion,'orders':{}}
            for label,names,expected in [('clean_first',(clean,damaged),'A'),('clean_second',(damaged,clean),'B')]:
                result=compare({'measured_audio_evidence':note(evidence,names)},criteria=(criterion,),keep_alive='5m')
                choice=result['judgments'][criterion]['judgment']
                row['orders'][label]={'choice':choice,'expected':expected,'passed':choice==expected,'result':result}
                print(case['id'],criterion,label,choice,flush=True)
            row['passed']=all(x['passed'] for x in row['orders'].values());report['pairs'].append(row)
            write_json(folder/'benchmark_report.json',report)
    report['correct_pairs']=sum(x['passed'] for x in report['pairs'])
    report['total_pairs']=len(report['pairs'])
    report['all_passed']=bool(report['total_pairs']>=24 and report['correct_pairs']==report['total_pairs'])
    write_json(folder/'benchmark_report.json',report)
finally:
    request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False})
