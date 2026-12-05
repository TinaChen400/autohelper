"""Resume UI-only validation from complete same-question local evidence."""
import hashlib
import json
from pathlib import Path
import shutil
import wave


def same_question_source(source, identity):
    """A resume hint belongs to one exact question, never to the next one."""
    if not source:
        return None
    try:
        saved = dict(json.loads((Path(source)/'identity.json').read_text(encoding='utf-8')))
        current = dict(identity)
    except (OSError, ValueError, TypeError):
        return None
    if not {'prompt', 'run'} <= current.keys() or not all(current.values()):
        return None
    return source if saved == current else None


def restore_recording(source,destination,identity,name,total):
    """Reuse only a complete same-question WAV matching its saved raw capture."""
    from v2_policy import enabled
    if enabled():
        from v2_resume import restore
        if restore(source,destination,identity,name,total):return True
    source,destination=Path(source),Path(destination)
    if name not in ('A','B','Reference1','Reference2'):raise ValueError('Invalid player')
    path=source/(name+'.wav');proof_path=source/(name+'_playback.json')
    if not path.exists() or not proof_path.exists():return False
    if dict(json.loads((source/'identity.json').read_text(encoding='utf-8')))!=dict(identity):return False
    proof=json.loads(proof_path.read_text(encoding='utf-8'));rows=proof.get('readings',[])
    if (proof.get('complete_playback_observed') is not True or proof.get('expected_seconds')!=total
            or len(rows)<2 or rows[0].get('current') not in (0,1,2,3)
            or rows[-1].get('current')!=total or any(r.get('total')!=total for r in rows)):return False
    from conversation_capture_evidence import capture_duration
    seconds,leading=capture_duration(path,name,total)
    if leading!=proof.get('leading_digital_silence_seconds',0):return False
    if not total<=seconds-leading<=total+12:return False
    digest=hashlib.sha256(path.read_bytes()).hexdigest();matches=[]
    for folder in source.glob('capture_'+name+'*'):
        raw=folder/'whole.wav';status=folder/'capture_status.json'
        if raw.exists() and status.exists():
            info=json.loads(status.read_text(encoding='utf-8'))
            if info.get('state')=='saved' and info.get('pcm_peak',0)>0 and hashlib.sha256(raw.read_bytes()).hexdigest()==digest:
                matches.append(folder)
    if len(matches)!=1:return False
    shutil.copy2(path,destination/path.name);shutil.copy2(proof_path,destination/proof_path.name)
    if hashlib.sha256((destination/path.name).read_bytes()).hexdigest()!=digest:return False
    (destination/(name+'_restored.json')).write_text(json.dumps({'source':str(source),'raw_capture':str(matches[0]),
        'audio_sha256':digest,'identity':identity,'complete_same_question_recording':True}),encoding='utf-8')
    return True


def same_question_recording_sources(root,identity,preferred=None,references=None,exclude=None):
    candidates=([Path(preferred)] if preferred else [])+sorted(
        (p for p in Path(root).iterdir() if p.is_dir()),key=lambda p:p.name,reverse=True)[:60]
    result=[];visited=set()
    for source in candidates:
        resolved=source.resolve()
        if resolved in visited or exclude is not None and resolved==Path(exclude).resolve():continue
        visited.add(resolved)
        if (source/'submit_attempt.json').exists() or same_question_source(source,identity) is None:continue
        if references is not None:
            try:schema=json.loads((source/'task_variant.json').read_text(encoding='utf-8'))
            except (OSError,ValueError):continue
            if not isinstance(schema,dict):continue
            if schema.get('reference_required')!=list(references):continue
        result.append(source)
    return result


def rejected_reference_hashes(sources,identity,name):
    """Quarantine the exact bad recording across all same-question copies."""
    if name not in ('Reference1','Reference2'):return set()
    rejected=set()
    for source,report in ((Path(s),Path(s)/filename) for s in sources
                          for filename in ('reference_result.json','reference_input_review.json')):
        try:
            result=json.loads(report.read_text(encoding='utf-8'))
            if (result.get('identity_backend')!='wavlm_speaker_verification_v1'
                or dict(result.get('question_identity',()))!=dict(identity)
                or same_question_source(source,identity) is None):continue
            issues=result.get('reference_input_issues',[])
            if not any(r.get('reference')==name and r.get('status')=='inconsistent_reference' for r in issues):continue
            digest=result.get('audio_sha256',{}).get(name)
            if digest and hashlib.sha256((source/(name+'.wav')).read_bytes()).hexdigest()==digest:rejected.add(digest)
        except (OSError,ValueError,KeyError,TypeError):continue
    return rejected


def restore_latest_recording(root,destination,identity,name,total,preferred=None,references=None,candidates=None):
    """Find an unsubmitted same-question original; every candidate still gets
    full duration, playback and raw-PCM hash validation before copying."""
    if total<=0:return None
    fields=dict(identity or ())
    if not {'prompt','run'}<=fields.keys() or any(not str(fields[k]).isdigit() or len(str(fields[k]))<5
                                               for k in ('prompt','run')):return None
    destination=Path(destination)
    if candidates is None:candidates=same_question_recording_sources(root,identity,preferred,references,exclude=destination)
    candidates=list(candidates)
    rejected=rejected_reference_hashes(candidates,identity,name)
    visited=set()
    for source in candidates:
        resolved=source.resolve()
        if resolved in visited or resolved==destination.resolve():continue
        visited.add(resolved)
        if (source/'submit_attempt.json').exists() or not (source/(name+'.wav')).exists():continue
        try:
            if same_question_source(source,identity) is None:continue
            if rejected and hashlib.sha256((source/(name+'.wav')).read_bytes()).hexdigest() in rejected:continue
            if references is not None:
                schema=json.loads((source/'task_variant.json').read_text(encoding='utf-8'))
                if schema.get('reference_required')!=list(references):continue
            if restore_recording(source,destination,identity,name,total):return source
        except (OSError,ValueError,KeyError,TypeError,AttributeError,EOFError,wave.Error):continue
    return None


def restore(source,destination,identity,durations):
    from v2_policy import enabled
    if enabled():
        from v2_ready_resume import restore as restore_v2
        restored=restore_v2(source,destination,identity,durations)
        if restored is not None:return restored
    source,destination=Path(source),Path(destination)
    read=lambda name:json.loads((source/name).read_text(encoding='utf-8'))
    if dict(read('identity.json'))!=dict(identity):raise RuntimeError('恢复题号不匹配，未使用旧录音。')
    review=read('conversation_review.json')
    hashes={}
    for name in ('A','B'):
        proof=read(name+'_playback.json');total=durations[name]
        rows=proof.get('readings',[])
        if (proof.get('complete_playback_observed') is not True or proof.get('expected_seconds')!=total
                or len(rows)<2 or rows[0].get('current') not in (0,1,2,3)
                or rows[-1].get('current')!=total or any(r.get('total')!=total for r in rows)):
            raise RuntimeError('恢复录音缺少完整起止证据：'+name)
        path=source/(name+'.wav')
        with wave.open(str(path),'rb') as audio:seconds=audio.getnframes()/audio.getframerate()
        if not total<=seconds<=total+12:raise RuntimeError('恢复录音长度不匹配：'+name)
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[name]!=review.get('audio_sha256',{}).get(name):raise RuntimeError('恢复录音与分析摘要不匹配：'+name)
    for name in ('A','B'):
        for suffix in ('.wav','_playback.json'):shutil.copy2(source/(name+suffix),destination/(name+suffix))
    # Restoring evidence never upgrades an unqualified recommendation to an
    # automatic submission. Every webpage replay is verified again.
    review['validated_for_live_auto_submit']=False
    (destination/'conversation_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
    for name in ('source_evidence_ready.json','review_replay_requests.json','pipeline_timing.json',
                 'reasoning_AB.json','reasoning_BA.json','overall_rationale.json',
                 'rationale_transcript_observation.json','rationale_passage_review.json','grounded_comment.json',
                 'rating_form_cache.json','rating_form_cache.png','user_rationale.json',
                 'direct_audio_sections.json','agent_online_review.json','five_field_review.json','source_detector_comparison.json',
                 'overall_delivery_review.json','direct_overall_resolution.json','phrase_interruption_check.json','paired_audio_tie_check.json','task_profile.json'):
        if (source/name).exists():shutil.copy2(source/name,destination/name)
    if not any((source/name).exists() for name in ('submit_attempt.json','agent_submit_consumed.json')):
        if (source/'agent_submit_authorization.json').exists():
            shutil.copy2(source/'agent_submit_authorization.json',destination/'agent_submit_authorization.json')
    if (source/'replay_progress.json').exists():
        shutil.copy2(source/'replay_progress.json',destination/'restored_replays.json')
    record={'source':str(source.resolve()),'audio_sha256':hashes,'same_question_verified':True,
            'model_recomputed':False,'automatic_submission_allowed':False}
    (destination/'restored_evidence.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record


def restore_completed_replays(driver,progress,durations):
    """Retain only exact planned intervals with recorded origin and completion."""
    restored=[];pending=[]
    for action in driver.queue:
        match=next((old for old in progress.get('completed',[]) if all(
            old.get(key)==value for key,value in action.to_dict().items() if key in ('id','player','kind','start','end'))),None)
        rows=(match or {}).get('readings',[])
        origins=[i for i,row in enumerate(rows) if action.start<=row.get('current',-100)<=action.start+2]
        tail=rows[origins[0]:] if origins else []
        values=[row.get('current',-1) for row in tail]
        verified=(match and action.end<=match.get('verified_end',-1)<=durations[action.player]
            and len(values)>=2 and values[-1]>=action.end and all(b>=a for a,b in zip(values,values[1:])))
        if verified:
            driver.completed.append({**match,'restored':True});restored.append(action.id)
        else:pending.append(action)
    driver.queue=pending;driver.progress()
    return restored
