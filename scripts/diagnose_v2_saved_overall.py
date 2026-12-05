"""Explicit one-case saved-audio diagnostic; never a production fallback gate."""
import hashlib,json,os,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_WORKFLOW_V2']='1'

def main():
 from model_process import configure_headless_model_errors
 configure_headless_model_errors()
 from audio_lab.direct_overall_resolution import resolve,load
 from audio_lab.durable_io import write_json
 from audio_lab.audio_device_lock import reserve_audio_gpu
 source=ROOT/'artifacts/conversation_auto/20261205_121021_065723'
 target=ROOT/'artifacts/v2_explicit_e4b_diagnostic_20261205'
 if target.exists():raise RuntimeError('诊断目录已存在，保留原件，未覆盖或重复推理。')
 target.mkdir()
 for path in source.iterdir():
  if path.is_file() and path.suffix.lower() in ('.json','.jsonl','.png','.wav'):shutil.copy2(path,target/path.name)
  if path.is_dir() and path.name.startswith('capture_'):shutil.copytree(path,target/path.name)
 result=json.loads((target/'conversation_review.json').read_text(encoding='utf-8'))
 started=time.monotonic()
 def factory():
  from audio_lab.gemma_audio_probe import Reviewer
  reviewer=Reviewer('nf4',variant='e4b')
  device=str(next(reviewer.model.parameters()).device)
  if not device.startswith('cuda'):raise RuntimeError('GPU-only：显式诊断模型未在CUDA')
  write_json(target/'diagnostic_audio_runtime.json',{'model':'gemma4-e4b-audio','device':device,
       'memory_policy':getattr(reviewer,'memory_policy',None),'explicit_single_case_diagnostic':True})
  return reviewer
 with reserve_audio_gpu():row=resolve(target,result,reviewer_factory=factory)
 elapsed=time.monotonic()-started
 write_json(target/'explicit_diagnostic_receipt.json',{'scope':'one saved question only; not default production gate',
     'source':str(source),'identity':result.get('question_identity'),'seconds':elapsed,'state':row['state'],
     'audio_sha256':{n:hashlib.sha256((target/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'},
     'original_failure_preserved':True,'desktop_input_sent':False})
 print(json.dumps({'state':row['state'],'choice':row.get('choice'),'text':row.get('text'),'error':row.get('error'),'seconds':elapsed},ensure_ascii=False),flush=True)
 if row['state']!='ready':return 1
 bound={**result,'overall_delivery_review':row}
 if load(target,bound,row) is None:raise RuntimeError('显式诊断结果绑定未通过，未生成恢复结果。')
 bound.update(state='candidate_ready',validated_for_live_auto_submit=False)
 bound['judgments']['overall']={'judgment':row['choice'],'uncertainty':'model_evidence_candidate',
      'reason':row['text'],'source':row['protocol']}
 write_json(target/'overall_delivery_review.json',row);write_json(target/'conversation_review.json',bound)
 write_json(target/'model_timing.json',{'total_seconds':elapsed,'includes_worker_startup_and_gpu_wait':True,
      'excludes_recording':True,'explicit_diagnostic':True,'previous_model_seconds':json.loads((source/'model_timing.json').read_text())['total_seconds']})
 return 0
if __name__=='__main__':raise SystemExit(main())
