"""Offline real text-model comparison of five frozen audio-observation sets."""
import os,sys,json,time,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 sources=[ROOT/'artifacts/v2_recent_ties_20261205_221932'/n for n in ['16453612','16453547','16453691','16453481']]
 sources.append(ROOT/'artifacts/dec06_current_rationale_repaired_v2')
 out=ROOT/'artifacts'/('dec06_preference_policy_'+time.strftime('%H%M%S'));out.mkdir();rows=[]
 for source in sources:
  identity=json.loads((source/'identity.json').read_text());dest=out/dict(identity)['prompt'];dest.mkdir()
  previous=json.loads((source/'overall_delivery_review.json').read_text())
  for name in ['identity.json','A.wav','B.wav','question_instructions.json','conversation_review.json','task_profile.json',
   'phrase_interruption_check.json','joint_audio_observations.json','joint_audio_raw.json','direct_audio_sections.json','audio_model_runtime.json']:
   shutil.copy2(source/name,dest/name)
  runtime=json.loads((dest/'audio_model_runtime.json').read_text());runtime['cached_audio_notes_reused']=True
  (dest/'audio_model_runtime.json').write_text(json.dumps(runtime,indent=2))
  env=os.environ.copy();env['AUTOHELPER_WORKFLOW_V2']='1';began=time.monotonic()
  with (dest/'worker.log').open('w',encoding='utf-8') as stream:
   process=subprocess.run([str(ROOT/'audio_lab/.venv_gpu/Scripts/python.exe'),'-X','utf8','-m','v2_single_worker',str(dest),'--cached'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
  result=json.loads((dest/'overall_delivery_review.json').read_text()) if (dest/'overall_delivery_review.json').exists() else {}
  rows.append({'identity':dict(identity),'source':str(source),'folder':str(dest),'previous_choice':previous['choice'],
   'new_choice':result.get('choice'),'state':result.get('state'),'error':result.get('error'),'exit_code':process.returncode,
   'seconds':time.monotonic()-began,'review':result})
  report={'scope':'offline actual Qwen GPU inference on frozen same-question audio observations; audio not recomputed; no desktop input',
   'no_outcome_quota_or_rotation':True,'cases':rows,'passed':len(rows)==5 and all(r['state']=='ready' and r['exit_code']==0 for r in rows)}
  (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
  print(json.dumps({k:v for k,v in rows[-1].items() if k!='review'},ensure_ascii=False),flush=True)
 print('REPORT '+str(out/'report.json'))
if __name__=='__main__':main()
