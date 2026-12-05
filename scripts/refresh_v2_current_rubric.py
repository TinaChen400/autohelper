"""One explicit revised-policy comparison after user corrected the rubric/wording."""
import json,os,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_WORKFLOW_V2']='1'
def main():
 from model_process import configure_headless_model_errors
 configure_headless_model_errors()
 from audio_lab.audio_device_lock import reserve_audio_gpu
 from audio_lab.durable_io import write_json
 from v2_single_comparison import finalize,load
 source=ROOT/'artifacts/conversation_auto/20261205_191318_422985'
 target=ROOT/'artifacts/v2_current_rubric_refresh_20261205'
 if target.exists():raise RuntimeError('保留已有版本，不覆盖重复比较')
 target.mkdir()
 for p in source.iterdir():
  if p.is_file() and p.suffix.lower() in ('.json','.jsonl','.png','.wav'):shutil.copy2(p,target/p.name)
  if p.is_dir() and p.name.startswith('capture_'):shutil.copytree(p,target/p.name)
 result=json.loads((source/'conversation_review.json').read_text(encoding='utf-8'))
 old=result.pop('overall_delivery_review')
 write_json(target/'previous_policy_review.json',old)
 result['elapsed_seconds']-=old.get('elapsed_seconds',0)
 began=time.monotonic()
 with reserve_audio_gpu():result=finalize(target,result)
 review=result['overall_delivery_review']
 receipt={'state':review['state'],'choice':review['choice'],'text':review.get('text'),'seconds':time.monotonic()-began,
  'scope':'one revised-policy comparison after explicit user feedback; not automatic rescoring or swap audit',
  'source':str(source),'audio_model_recomputed':False,'desktop_input_sent':False,
  'same_question':review.get('question_identity'),'previous_review_preserved':True,
  'previous_text_seconds':old['elapsed_seconds'],'timing':review.get('timing'),
  'current_model_including_reused_audio_stage_seconds':result['elapsed_seconds'],
  'not_fresh_full_pipeline_timing':True,'bound_result_loads':load(target,result) is not None,'error':review.get('error')}
 write_json(target/'rubric_refresh_receipt.json',receipt)
 print(json.dumps(receipt,ensure_ascii=False),flush=True)
 return 0 if review['state']=='ready' and receipt['bound_result_loads'] else 1
if __name__=='__main__':raise SystemExit(main())
