"""Qualify only installed small-model stages using the saved real same-case run."""
import argparse,hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    from audio_lab.model_runtime import fingerprint
    from audio_lab.durable_io import write_json
    base=ROOT/'artifacts/incidents/20261123_overall_rationale'
    cpu=Path((base/'latest_rerun.txt').read_text(encoding='utf-8'))
    gpu=Path((base/'latest_gpu_benchmark.txt').read_text(encoding='utf-8'))
    cache=read(cpu/'stage_cache.json');benchmark=read(gpu/'benchmark.json')
    a,b=(read(p/'naturalness.json') for p in (cpu,gpu))
    x,y=(read(p/'asr_report.json') for p in (cpu,gpu))
    checks={
        'same_audio':all(digest(cpu/f'{n}.wav')==digest(gpu/f'{n}.wav') for n in ('A','B')),
        'same_context':digest(cpu/'task_context.json')==digest(gpu/'task_context.json'),
        'cpu_provenance':all(cache[s]['script_hash']==digest(ROOT/'audio_lab'/script) and cache[s]['output_hash']==digest(cpu/output)
            for s,script,output in [('naturalness','naturalness_trial.py','naturalness.json'),('asr','evaluate_clips.py','asr_report.json')]),
        'real_cuda':b['device']==y['transcription_backend']['device']=='cuda',
        'asr_exact':x['transcripts']==y['transcripts'],
        'scores_equivalent':max(abs(a['scores'][n]['mos']-b['scores'][n]['mos']) for n in ('A','B'))<1e-4,
        'workers_passed':all(benchmark['stages'][s]['exit_code']==0 for s in ('naturalness','asr')),
    }
    report={'passed':all(checks.values()),'checks':checks,'cpu':str(cpu),'gpu':str(gpu),
        'fingerprint':fingerprint(),'validated_questions':1,'validated_clips':2,
        'scope':'naturalness and ASR small models, one saved short A/B question; not E4B or long-run hardware qualification',
        'unattended_qualified':False,'applied':False}
    if args.apply:
        if not report['passed']:raise RuntimeError('Qualification failed: '+str(checks))
        target=ROOT/'artifacts/gpu_environment_validation.json'
        backup=base/'gpu_environment_validation_before_20261123.json'
        if target.exists() and not backup.exists():shutil.copy2(target,backup)
        write_json(target,{'enabled':True,'stages':['naturalness','asr'],'fingerprint':report['fingerprint'],
            'validated_at_epoch':time.time(),'validated_cases':2,'validated_questions':1,
            'evidence':str(base/'gpu_requalification.json'),
            'qualification':'saved_output_equivalence_and_real_GPU_inference','unattended_qualified':False,
            'limitations':report['scope']})
        report['applied']=True
    write_json(base/'gpu_requalification.json',report)
    print(json.dumps(report))

if __name__=='__main__':main()
