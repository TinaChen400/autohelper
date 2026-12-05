"""Fresh real GPU inference of retained recent tie cases; never desktop input."""
import sys,os,json,time,hashlib,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
CASES=['20261205_193855_882430','20261205_204519_120950','20261205_210224_116188','20261205_215453_635718']
def main():
 import soundfile as sf
 import numpy as np
 target=ROOT/'artifacts'/('v2_recent_ties_'+time.strftime('%Y%m%d_%H%M%S'))
 target.mkdir();report={'scope':'offline saved original audio, fresh inference, original A then B, no outcome quota','cases':[]}
 cached=json.loads((Path(sys.argv[1])/'report.json').read_text(encoding='utf-8'))['cases'] if len(sys.argv)>1 else None
 report['audio_notes_reused_from_explicit_offline_batch']=str(sys.argv[1]) if cached else None
 for index,name in enumerate(CASES):
  source=Path(cached[index]['folder']) if cached else ROOT/'artifacts/conversation_auto'/name
  identity=json.loads((source/'identity.json').read_text());dest=target/dict(identity)['prompt'];dest.mkdir()
  row={'identity':dict(identity),'source':str(source),'old_choice':'Both Good','folder':str(dest),'audio':{}}
  for f in ['identity.json','question_instructions.json','A.wav','B.wav']:
   shutil.copy2(source/f,dest/f)
  if cached:
   for f in ['conversation_review.json','task_profile.json','phrase_interruption_check.json','joint_audio_observations.json','joint_audio_raw.json','direct_audio_sections.json','audio_model_runtime.json','v2_audio_stage_exit.json']:
    shutil.copy2(source/f,dest/f)
  for n in 'AB':
   audio,rate=sf.read(dest/(n+'.wav'));peak=float(np.max(np.abs(audio)))
   row['audio'][n]={'seconds':len(audio)/rate,'peak':peak,'sha256':hashlib.sha256((dest/(n+'.wav')).read_bytes()).hexdigest()}
   if peak<.001:raise RuntimeError('Silent retained recording: '+str(source))
  began=time.monotonic();env=os.environ.copy();env['AUTOHELPER_WORKFLOW_V2']='1'
  with (dest/'worker.log').open('w',encoding='utf-8') as log:
   proc=subprocess.run([sys.executable,'-X','utf8','-m','v2_single_worker',str(dest)]+(['--cached'] if cached else []),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  row.update(exit_code=proc.returncode,wall_seconds=time.monotonic()-began)
  for filename,key in [('overall_delivery_review.json','decision'),('joint_audio_observations.json','joint'),('v2_audio_stage_exit.json','stage')]:
   p=dest/filename
   if p.exists():row[key]=json.loads(p.read_text(encoding='utf-8'))
  report['cases'].append(row);report['passed']=len(report['cases'])==len(CASES) and all(c.get('exit_code')==0 and c.get('decision',{}).get('state')=='ready' for c in report['cases'])
  (target/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
  print(json.dumps({'identity':row['identity'],'state':row.get('decision',{}).get('state'),'choice':row.get('decision',{}).get('choice'),'error':row.get('decision',{}).get('error'),'seconds':row['wall_seconds'],'folder':str(dest)}),flush=True)
 print('REPORT '+str(target/'report.json'),flush=True)
if __name__=='__main__':main()
