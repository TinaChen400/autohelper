"""Explicit local referent correction, preserving the one real model response."""
import hashlib,json,os,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_WORKFLOW_V2']='1'
def main():
 from audio_lab.durable_io import write_json
 from v2_single_comparison import sources,validate,fingerprint,load
 source=ROOT/'artifacts/v2_current_rubric_refresh_20261205'
 target=ROOT/'artifacts/v2_current_rubric_normalized_20261205'
 if target.exists():raise RuntimeError('保留已有本地完成证据，不覆盖')
 result=json.loads((source/'conversation_review.json').read_text(encoding='utf-8'));old=result['overall_delivery_review']
 if old.get('error')!='单次结果理由措辞未通过；未重新比较' or old.get('comparison_count')!=1:raise RuntimeError('不是已核验的单次理由格式失败')
 identity,hashes,notes_sha,phrase_sha,packet=sources(source,result)
 if (old['question_identity'],old['audio_sha256'],old['source_notes_sha256'],old['phrase_check_sha256'])!=(identity,hashes,notes_sha,phrase_sha):raise RuntimeError('原始推理证据不一致')
 runtime=old['runtime']
 if runtime.get('size',0)<=0 or runtime['size']!=runtime.get('size_vram'):raise RuntimeError('原推理未核验全GPU驻留')
 response=json.loads((source/'v2_single_response.json').read_text(encoding='utf-8'))
 candidate=validate(response['message']['content'],packet,hashes)
 original=json.loads(response['message']['content'])
 if candidate['choice']!=original['choice'] or candidate['evidence']!=original['evidence']:raise RuntimeError('本地修正不得改判或改依据')
 shutil.copytree(source,target)
 write_json(target/'overall_delivery_review_before_local_normalization.json',old)
 record={**old,'state':'ready','choice':candidate['choice'],'text':candidate['text'],'candidate':candidate,'error':None,
   'implementation_sha256':fingerprint(),'inference_implementation_sha256':old['implementation_sha256'],
   'local_wording_completion':{'source':str(source),'prior_review_sha256':hashlib.sha256((source/'overall_delivery_review.json').read_bytes()).hexdigest(),
     'original_text':original['text'],'corrected_text':candidate['text'],'method':'Both speakers -> Both versions referent only',
     'additional_model_calls':0,'choice_unchanged':True,'evidence_unchanged':True,
     'model_response_sha256':hashlib.sha256((source/'v2_single_response.json').read_bytes()).hexdigest()}}
 result.update(overall_delivery_review=record,state='candidate_ready')
 result['judgments']['overall']={'judgment':candidate['choice'],'uncertainty':'model_evidence_candidate','reason':candidate['text'],'source':record['protocol']}
 write_json(target/'overall_delivery_review.json',record);write_json(target/'conversation_review.json',result)
 write_json(target/'analysis_progress.json',{'phase':'complete','state':'overall_choice_and_reason_ready','local_correction_only':True})
 if load(target,result) is None:raise RuntimeError('本地完成后绑定未通过')
 print(json.dumps({'state':'ready','choice':candidate['choice'],'text':candidate['text'],'additional_model_calls':0,'source':str(source),'target':str(target)},ensure_ascii=False))
 return 0
if __name__=='__main__':raise SystemExit(main())
