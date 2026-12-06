"""Repair only the saved same-question reason, with immutable decision provenance."""
import sys,os,json,hashlib,subprocess,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_WORKFLOW_V2']='1'
def main():
 from audio_lab import overall_delivery_review as base
 from audio_lab.local_reasoner import retain_model_for_task
 from v2_single_comparison import sources,validate,load,fingerprint
 from v2_rationale_repair import repair,STYLE_ERRORS
 from resource_limits import apply_process_limits,worker_environment
 os.environ.update(worker_environment());apply_process_limits()
 source,dest=map(Path,sys.argv[1:3]);result=json.loads((source/'conversation_review.json').read_text());old=result['overall_delivery_review']
 # The host injects transient Git config pairs that may be incomplete in a
 # nested Python process. This read-only provenance query uses normal repo
 # configuration, never writes config or changes the working tree.
 git_env={k:v for k,v in os.environ.items() if not k.startswith('GIT_CONFIG_')}
 previous=subprocess.check_output(['git','show','c0af42b:v2_single_comparison.py'],cwd=ROOT,env=git_env)
 # Git stores LF; compare both line endings to the exact decision hash saved
 # by the original run. No old or unknown policy can be upgraded here.
 assert old['decision_source_sha256'] in {hashlib.sha256(previous).hexdigest(),hashlib.sha256(previous.replace(b'\n',b'\r\n')).hexdigest()}
 def voting_region(code):return code[code.index('        system=('):code.index("        write_json(folder/'v2_single_response.json',reply)")]
 assert voting_region(previous.decode().replace('\r\n','\n'))==voting_region((ROOT/'v2_single_comparison.py').read_text())
 assert old['decision_policy_sha256']==hashlib.sha256((ROOT/'v2_preference_policy.py').read_bytes()).hexdigest()
 prior_style=subprocess.check_output(['git','show','c0af42b:v2_reason_style.py'],cwd=ROOT,env=git_env).decode().replace('\r\n','\n')
 assert prior_style==(ROOT/'v2_reason_style.py').read_text()
 assert old['state']=='unresolved' and old['error'] in STYLE_ERRORS and old['comparison_count']==1
 assert old['runtime']['size']==old['runtime']['size_vram']>0
 identity,hashes,notes_sha,phrase_sha,packet=sources(source,result)
 assert (identity,hashes,notes_sha,phrase_sha)==(old['question_identity'],old['audio_sha256'],old['source_notes_sha256'],old['phrase_check_sha256'])
 candidate=json.loads(json.loads((source/'v2_single_response.json').read_text())['message']['content'])
 shutil.copytree(source,dest)
 with retain_model_for_task():
  try:fixed=repair(dest,candidate,packet,hashes,base.request,validate,base.MODEL)
  finally:base.request('/api/generate',{'model':base.MODEL,'keep_alive':0,'stream':False},timeout=30)
 proof=json.loads((dest/'v2_rationale_rewrite.json').read_text())
 assert all(fixed[k]==candidate[k] for k in ('choice','uncertainty','evidence','comparison'))
 provenance={'source':str(source.resolve()),'choice_recomputed':False,'audio_recomputed':False,
   'original_review_sha256':hashlib.sha256((source/'overall_delivery_review.json').read_bytes()).hexdigest(),
   'original_response_sha256':hashlib.sha256((source/'v2_single_response.json').read_bytes()).hexdigest(),
   'original_decision_source_commit':'c0af42b','decision_prompt_and_policy_unchanged':True}
 row={**old,'state':'ready','choice':fixed['choice'],'text':fixed['text'],'candidate':fixed,'error':None,
      'implementation_sha256':fingerprint(),'rationale_rewrite_count':1,'rationale_repair_provenance':provenance,
      'runtime':proof['runtime']}
 result.update(state='candidate_ready',overall_delivery_review=row)
 result['judgments']['overall']={'judgment':row['choice'],'reason':row['text'],'uncertainty':'model_evidence_candidate','source':row['protocol']}
 for name,value in [('conversation_review.json',result),('overall_delivery_review.json',row),('rationale_repair_provenance.json',provenance)]:
  (dest/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
 assert load(dest,result) is not None
 print(json.dumps({'ready':True,'choice':row['choice'],'text':row['text'],'rewrite_seconds':proof['seconds'],'source':str(dest),'choice_recomputed':False},ensure_ascii=False))
if __name__=='__main__':main()
