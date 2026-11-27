"""One saved-case benchmark; no desktop input or runtime qualification changes."""
import ctypes,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

class Memory(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
        ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]

def sample():
    mem=Memory();mem.length=ctypes.sizeof(mem)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=0x08000000)
    values=[float(v.strip()) for v in gpu.stdout.strip().split(',')]
    return {'epoch':time.time(),'available_ram_mib':mem.available/2**20,'ram_load_percent':mem.load,
        'gpu_used_mib':values[0],'gpu_temperature_c':values[1],'gpu_utilization_percent':values[2]}

def ocr(folder):
    import cv2
    from vision import Detector
    from rating_reader import read_rating_screen
    from isolated_ocr import shared_ocr
    result={};start=time.perf_counter();detector=Detector()
    result['detector_init_seconds']=time.perf_counter()-start
    initial=cv2.imread(str(ROOT/'artifacts/incidents/20261123_overall_rationale/ui/initial.png'))
    for name in ('players_cold','players_warm'):
        start=time.perf_counter();targets=detector.detect(initial)
        result[name]={'seconds':time.perf_counter()-start,'targets':str(targets)[:1200]}
    form=cv2.imread(str(ROOT/'artifacts/incidents/20261123_overall_rationale/user_screenshot_1.png'))
    for name in ('form_cold','form_warm'):
        start=time.perf_counter();screen=read_rating_screen(detector,form)
        result[name]={'seconds':time.perf_counter()-start,'schema':screen.get('form_schema'),
            'rows':[{'key':r['key'],'selected':r.get('selected')} for r in screen['rows']]}
    (folder/'ocr_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    shared_ocr().close()

def main():
    if '--ocr' in sys.argv:return ocr(Path(sys.argv[-1]))
    folder=ROOT/'artifacts/incidents/20261123_overall_rationale'/('gpu_benchmark_'+time.strftime('%Y%m%d_%H%M%S'))
    folder.mkdir();(folder.parent/'latest_gpu_benchmark.txt').write_text(str(folder),encoding='utf-8')
    source=Path((folder.parent/'latest_rerun.txt').read_text(encoding='utf-8'))
    for name in ('A.wav','B.wav','clip_manifest.json','session.json','task_context.json'):
        shutil.copy2(source/name,folder/name)
    env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONIOENCODING':'utf-8'}
    gpu=str(ROOT/'audio_lab/.venv_gpu/Scripts/python.exe');cpu=str(ROOT/'audio_lab/.venv/Scripts/python.exe')
    wrapper=str(ROOT/'resource_worker.py')
    stages=[('naturalness',[gpu,wrapper,str(ROOT/'audio_lab/naturalness_trial.py'),str(folder),'--device','cuda','--responses-only']),
        ('asr',[gpu,wrapper,str(ROOT/'audio_lab/evaluate_clips.py'),str(folder),'--stage','asr','--output',str(folder/'asr_report.json')]),
        ('quality',[cpu,wrapper,str(ROOT/'audio_lab/evaluate_clips.py'),str(folder),'--stage','quality','--output',str(folder/'quality_report.json')]),
        ('ocr',[sys.executable,str(Path(__file__).resolve()),'--ocr',str(folder)])]
    report={'stages':{},'samples':[],'real_ui_operated':False,'runtime_configuration_changed':False}
    for stage,command in stages:
        print('starting '+stage,flush=True);start=time.monotonic()
        with (folder/(stage+'.log')).open('w',encoding='utf-8') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,creationflags=0x08000000)
            try:
                while process.poll() is None:
                    report['samples'].append({'stage':stage,**sample()})
                    if time.monotonic()-start>180:raise TimeoutError(stage)
                    time.sleep(.75)
            finally:
                if process.poll() is None:
                    from model_process import stop_owned_tree
                    stop_owned_tree(process)
        report['stages'][stage]={'wall_seconds':time.monotonic()-start,'exit_code':process.returncode}
        (folder/'benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(stage+' '+str(report['stages'][stage]),flush=True)
        if process.returncode:break
    print(str(folder),flush=True)

if __name__=='__main__':main()
