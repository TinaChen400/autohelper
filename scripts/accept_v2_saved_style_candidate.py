"""Revalidate unchanged raw candidate after a local style-filter repair; no inference."""
import sys,json,shutil,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 import os
 os.environ['AUTOHELPER_WORKFLOW_V2']='1'
 source,dest=map(Path,sys.argv[1:3])
 from v2_single_comparison import sources,validate,load,fingerprint
 result=json.loads((source/'conversation_review.json').read_text());old=result['overall_delivery_review']
 # This one-off repair must never upgrade an old judgment across a change in
 # decision policy. Historical pre-provenance records require fresh inference.
 assert old.get('decision_source_sha256')==hashlib.sha256((ROOT/'v2_single_comparison.py').read_bytes()).hexdigest(),'Decision code changed or unproven; fresh comparison required'
 assert old.get('decision_policy_sha256')==hashlib.sha256((ROOT/'v2_preference_policy.py').read_bytes()).hexdigest(),'Decision policy changed; fresh comparison required'
 assert old['state']=='unresolved' and old['error']=='理由缺少具体听感或使用泛化措辞；未重新比较'
 assert old['comparison_count']==1 and old['order']==['A','B'] and old['swap_check_performed'] is False
 assert old['runtime']['size']==old['runtime']['size_vram']>0
 identity,hashes,notes_sha,phrase_sha,packet=sources(source,result)
 assert (identity,hashes,notes_sha,phrase_sha)==(old['question_identity'],old['audio_sha256'],old['source_notes_sha256'],old['phrase_check_sha256'])
 raw=json.loads((source/'v2_single_response.json').read_text())
 candidate=validate(raw['message']['content'],packet,hashes)
 shutil.copytree(source,dest)
 row={**old,'state':'ready','choice':candidate['choice'],'text':candidate['text'],'candidate':candidate,'error':None,
      'implementation_sha256':fingerprint(),'style_filter_revalidation':{'source':str(source.resolve()),
      'original_review_sha256':hashlib.sha256((source/'overall_delivery_review.json').read_bytes()).hexdigest(),
      'raw_response_sha256':hashlib.sha256((source/'v2_single_response.json').read_bytes()).hexdigest(),
      'original_implementation_sha256':old['implementation_sha256'],'model_recomputed':False,'choice_or_facts_edited':False}}
 result.update(overall_delivery_review=row,state='candidate_ready')
 result['judgments']['overall']={'judgment':row['choice'],'reason':row['text'],'uncertainty':'model_evidence_candidate','source':row['protocol']}
 (dest/'overall_delivery_review.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
 (dest/'conversation_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 assert load(dest,result) is not None
 print(json.dumps(row['style_filter_revalidation'],ensure_ascii=False))
if __name__=='__main__':main()
