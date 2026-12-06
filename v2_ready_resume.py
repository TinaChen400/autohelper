"""Reuse qualified same-task results with auditable v2 partial audio."""
import json,hashlib,shutil
from pathlib import Path
from v2_resume import restore as restore_audio

def restore(source,destination,identity,durations):
 source,destination=Path(source),Path(destination)
 read=lambda n:json.loads((source/n).read_text(encoding='utf-8'))
 result=read('conversation_review.json')
 if dict(read('identity.json'))!=dict(identity) or result.get('inference_device')!='cuda':return None
 target_identity=destination/'identity.json'
 if target_identity.exists() and dict(json.loads(target_identity.read_text(encoding='utf-8')))!=dict(identity):raise RuntimeError('v2 恢复目标题号冲突')
 if not target_identity.exists():target_identity.write_text(json.dumps(list(identity)),encoding='utf-8')
 from audio_lab.overall_delivery_review import load_review,needs_completion
 review=load_review(source,result)
 if review is None or needs_completion(source,result):return None
 hashes={}
 for name in 'AB':
  if not restore_audio(source,destination,identity,name,durations[name]):raise RuntimeError('v2 已有模型结果的录音链核验失败：'+name)
  hashes[name]=hashlib.sha256((destination/(name+'.wav')).read_bytes()).hexdigest()
 if hashes!=result.get('audio_sha256') or hashes!=review.get('audio_sha256'):raise RuntimeError('v2 已有模型结果的音频哈希冲突')
 names=('conversation_review','source_evidence_ready','review_replay_requests','pipeline_timing',
        'reasoning_AB','reasoning_BA','overall_rationale','rationale_transcript_observation',
        'rationale_passage_review','grounded_comment','rating_form_cache','user_rationale',
        'direct_audio_sections','overall_delivery_review','direct_overall_resolution',
        'phrase_interruption_check','paired_audio_tie_check','task_profile','audio_model_runtime',
        'reasoner_runtime','model_timing','audio_notes_checkpoint','joint_audio_observations','joint_audio_raw','v2_audio_stage_exit',
        'v2_single_response','v2_rationale_rewrite','joint_audio_raw_attempt_1','joint_audio_raw_attempt_2')
 for name in names:
  for suffix in ('.json','.png'):
   p=source/(name+suffix)
   if p.exists():shutil.copy2(p,destination/p.name)
 result['validated_for_live_auto_submit']=False
 (destination/'conversation_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 if load_review(destination,result) is None:raise RuntimeError('v2 恢复后模型结果绑定核验失败')
 record={'source':str(source.resolve()),'audio_sha256':hashes,'same_question_verified':True,
         'model_recomputed':False,'automatic_submission_allowed':False,'partial_audio_kept_explicit':True}
 (destination/'restored_evidence.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
 return record
