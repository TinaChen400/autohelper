"""One fresh wording repair on saved same-question evidence, no audio replay/UI."""
import os,sys,json,time,shutil,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_WORKFLOW_V2']='1'
from audio_lab.local_reasoner import retain_model_for_task

@retain_model_for_task()
def main():
 from v2_single_comparison import sources,validate
 from v2_decision_edges import canonical
 from v2_rationale_repair import repair
 from audio_lab.local_reasoner import request
 from audio_lab.overall_delivery_review import MODEL
 source=ROOT/'artifacts/conversation_auto/20261207_183149_735727'
 target=ROOT/'artifacts'/('dec07_locked_reason_'+str(time.time_ns()));target.mkdir()
 names=['A.wav','B.wav','identity.json','direct_audio_sections.json','phrase_interruption_check.json',
        'joint_audio_observations.json','joint_audio_raw_attempt_1.json','conversation_review.json','question_instructions.json']
 for name in names:shutil.copy2(source/name,target/name)
 for name in ['joint_audio_raw_attempt_2.json']:
  if (source/name).exists():shutil.copy2(source/name,target/name)
 before={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names}
 old=json.loads((source/'overall_delivery_review.json').read_text(encoding='utf-8'))
 result=json.loads((target/'conversation_review.json').read_text(encoding='utf-8'))
 candidate=canonical(old['decision_assessment']);assert candidate['choice']=='A'
 _,hashes,_,_,packet=sources(target,result);calls=[]
 def call(path,payload=None,**kwargs):
  if path=='/api/chat':calls.append(payload)
  return request(path,payload,**kwargs)
 began=time.monotonic()
 try:fixed=repair(target,candidate,packet,hashes,call,validate,MODEL)
 finally:
  if calls:request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False},timeout=30)
 assert fixed['choice']==candidate['choice'] and fixed['evidence']==candidate['evidence'] and len(calls)<=1
 assert before=={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names}
 report={'passed':True,'scope':'production locked rationale repair; local grounded cleanup or one GPU wording call; no audio replay or preference comparison',
  'choice':fixed['choice'],'text':fixed['text'],'seconds':time.monotonic()-began,'rewrite_calls':len(calls),
  'comparison_calls':0,'audio_calls':0,'desktop_input_sent':False,'original_evidence_unchanged':True,
  'input_sha256':before,'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
  ['v2_single_comparison.py','v2_rationale_repair.py','v2_reason_style.py']}}
 (target/'acceptance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 (ROOT/'artifacts/dec07_locked_reason_location.json').write_text(json.dumps({'target':str(target)}),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
