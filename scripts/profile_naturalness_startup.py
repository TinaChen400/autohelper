"""Measure the same bounded naturalness worker's startup/import/inference parts."""
import json,os,runpy,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    from resource_limits import worker_environment,apply_process_limits,configure_torch,process_slot
    os.environ.update(worker_environment())
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        HF_HOME=str(ROOT/'audio_lab/models/utmos-hf'),TORCH_HOME=str(ROOT/'audio_lab/models/utmos-torch'))
    folder=Path(sys.argv[1]).resolve();times={};started=time.monotonic()
    def timed(name,function):
        t=time.monotonic()
        try:return function()
        finally:times[name]=round(time.monotonic()-t,6)
    timed('apply_resource_limits',apply_process_limits)
    from audio_lab.gpu_runtime import cuda_paths
    handles=timed('configure_dll_paths',cuda_paths)
    slot=process_slot(ROOT/'artifacts/model_pipeline.lock',timeout=180)
    timed('wait_for_model_slot',slot.__enter__)
    try:
        os.environ['AUTOHELPER_MODEL_SLOT_PID']=str(os.getpid())
        torch=timed('import_torch',lambda:__import__('torch'))
        timed('configure_torch',lambda:configure_torch(torch))
        timed('import_utmos_and_dependencies',lambda:__import__('utmosv2'))
        sys.argv=[str(ROOT/'audio_lab/naturalness_trial.py'),str(folder),'--responses-only','--threads','4']
        timed('naturalness_main_after_imports',lambda:runpy.run_path(sys.argv[0],run_name='__main__'))
    finally:slot.__exit__(None,None,None)
    times['total_instrumented_worker']=round(time.monotonic()-started,6)
    (folder/'startup_phase_times.json').write_text(json.dumps(times,indent=2),encoding='utf-8')
    result=json.loads((folder/'naturalness.json').read_text(encoding='utf-8'))
    report={'seconds':times,'model_load_seconds':result['load_and_download_seconds'],
            'A_inference_seconds':result['scores']['A']['seconds'],
            'B_inference_seconds':result['scores']['B']['seconds'],
            'scores':{n:r['mos'] for n,r in result['scores'].items()},'desktop_input_sent':False}
    (folder/'startup_profile.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
