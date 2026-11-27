"""Recheck installed GPU stages against today's immutable saved CPU outputs."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    from audio_lab.runtime_health import probe_cuda
    from audio_lab.model_runtime import fingerprint
    from audio_lab.durable_io import write_json
    output=ROOT/'artifacts/gpu_revalidation_20261115';output.mkdir(parents=True,exist_ok=True)
    report={'runtime':probe_cuda(ROOT,force=True),'cases':[],'window_input_sent':False,'security_settings_changed':False}
    if not report['runtime']['ready']:raise RuntimeError(report['runtime'])
    environment={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONIOENCODING':'utf-8'}
    exe=ROOT/'audio_lab/.venv_gpu/Scripts/python.exe'
    for suffix in ('153954_180101','153803_019437'):
        source=ROOT/'audio_lab/sessions'/('integrated_session_20261115_'+suffix)
        folder=output/suffix;folder.mkdir(exist_ok=True)
        names=[n for n in ('Input.wav','A.wav','B.wav','clip_manifest.json','naturalness.json','asr_report.json','stage_cache.json') if (source/n).exists()]
        hashes={n:digest(source/n) for n in names}
        for n in names:
            if n not in ('naturalness.json','asr_report.json','stage_cache.json'):shutil.copy2(source/n,folder/n)
        baseline=json.loads((source/'naturalness.json').read_text(encoding='utf-8'))
        transcripts=json.loads((source/'asr_report.json').read_text(encoding='utf-8'))
        cache=json.loads((source/'stage_cache.json').read_text(encoding='utf-8'))
        provenance=all(cache[s]['script_hash']==digest(ROOT/'audio_lab'/f)
                       and cache[s]['output_hash']==digest(source/o)
                       for s,f,o in [('asr','evaluate_clips.py','asr_report.json'),('naturalness','naturalness_trial.py','naturalness.json')])
        for stage,command in [
            ('asr',[str(exe),str(ROOT/'audio_lab/evaluate_clips.py'),str(folder),'--stage','asr','--output',str(folder/'asr_report.json')]),
            ('naturalness',[str(exe),str(ROOT/'audio_lab/naturalness_trial.py'),str(folder),'--device','cuda','--responses-only'])]:
            print(suffix+' '+stage,flush=True)
            with (folder/(stage+'.log')).open('w',encoding='utf-8') as stream:
                subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=environment,check=True,timeout=180,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        current=json.loads((folder/'naturalness.json').read_text(encoding='utf-8'))
        asr=json.loads((folder/'asr_report.json').read_text(encoding='utf-8'))
        delta=max(abs(current['scores'][n]['mos']-baseline['scores'][n]['mos']) for n in current['scores'])
        row={'source':str(source),'clips':len(current['scores']),'baseline_code_and_output_verified':provenance,
             'asr_exact_match':asr['transcripts']==transcripts['transcripts'],'max_mos_difference':delta,
             'asr_device':asr['transcription_backend']['device'],'naturalness_device':current['device'],
             'source_unchanged':all(digest(source/n)==h for n,h in hashes.items())}
        row['passed']=provenance and row['asr_exact_match'] and delta<1e-4 and row['source_unchanged'] and row['asr_device']==row['naturalness_device']=='cuda'
        report['cases'].append(row);write_json(output/'report.json',report)
    report['passed']=all(c['passed'] for c in report['cases'])
    if report['passed']:
        previous=ROOT/'artifacts/gpu_environment_validation.json'
        shutil.copy2(previous,output/'prior_environment_validation.json')
        write_json(previous,{'enabled':True,'stages':['naturalness','asr'],'fingerprint':fingerprint(),
                             'validated_at_epoch':time.time(),'validated_cases':sum(c['clips'] for c in report['cases']),
                             'evidence':str(output/'report.json'),'qualification':'saved_output_equivalence_and_real_GPU_inference',
                             'unattended_qualified':False})
    write_json(output/'report.json',report)
    print(json.dumps(report,ensure_ascii=True),flush=True)


if __name__=='__main__':main()
