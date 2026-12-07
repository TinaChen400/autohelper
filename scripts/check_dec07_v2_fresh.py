"""Real retained-audio inference, no UI, no old notes or model result reuse."""
import os,sys,json,shutil,time,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_WORKFLOW_V2']='1'

def main():
 if len(sys.argv)==3:
  target=Path(sys.argv[2])
  if sys.argv[1]=='--audio':
   from v2_joint_audio_notes import run
   from audio_lab.audio_device_lock import reserve_audio_gpu
   with reserve_audio_gpu():run(target)
  elif sys.argv[1]=='--text':
   from v2_single_comparison import evaluate
   result=json.loads((target/'conversation_review.json').read_text(encoding='utf-8'))
   review=evaluate(target,result)
   assert review['state']=='ready',review
  else:raise ValueError('unknown stage')
  return
 source=ROOT/'artifacts/conversation_auto/20261207_155308_575268'
 target=ROOT/'artifacts'/('dec07_fresh_audio_and_casual_reason_'+str(time.time_ns()));target.mkdir(exist_ok=False)
 names=('identity.json','A.wav','B.wav','question_instructions.json')
 before={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names}
 for n in names:shutil.copy2(source/n,target/n)
 began=time.monotonic()
 subprocess.run([str(ROOT/'audio_lab/.venv_gpu/Scripts/python.exe'),'-X','utf8',__file__,'--audio',str(target)],check=True)
 audio_seconds=time.monotonic()-began
 # Match production: the audio child fully exits before loading Qwen.
 subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-X','utf8',__file__,'--text',str(target)],check=True)
 from v2_single_comparison import load
 result=json.loads((target/'conversation_review.json').read_text(encoding='utf-8'))
 review=json.loads((target/'overall_delivery_review.json').read_text(encoding='utf-8'))
 assert review['state']=='ready',review
 assert load(target,{**result,'overall_delivery_review':review})
 assert before=={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names}
 report={'passed':True,'scope':'offline fresh full retained A/B GPU inference, not new online question',
  'audio_seconds':audio_seconds,'total_seconds':time.monotonic()-began,
  'choice':review['choice'],'text':review['text'],'desktop_input_sent':False,
  'original_evidence_unchanged':True,'input_sha256':before,
  'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
   ['v2_joint_audio_notes.py','v2_audio_output.py','v2_single_comparison.py','v2_reason_style.py','v2_rationale_repair.py']}}
 (target/'acceptance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 (ROOT/'artifacts/dec07_fresh_acceptance_location.json').write_text(json.dumps({'target':str(target)}),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
