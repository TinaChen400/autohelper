"""Keep real same-question capture sources across empty failed attempts."""
import json,hashlib
from pathlib import Path

def identity_at(folder):
    try:
        value=dict(json.loads((Path(folder)/'identity.json').read_text(encoding='utf-8')))
        if set(value)=={'prompt','run'} and all(str(v).isdigit() and len(str(v))>=5 for v in value.values()):return value
    except (OSError,ValueError,TypeError):pass
    return None

def records(folder,identity):
    folder=Path(folder)
    if not identity or identity_at(folder)!=dict(identity) or (folder/'submit_attempt.json').exists():return {}
    result={}
    for name in 'AB':
        try:
            row=json.loads((folder/(name+'_playback.json')).read_text(encoding='utf-8'))
            total=row.get('expected_seconds');wav=folder/(name+'.wav')
            if (not isinstance(total,(int,float)) or isinstance(total,bool) or total<=0
                    or dict(row.get('identity',identity))!=dict(identity)
                    or wav.stat().st_size<=44 or not row.get('audio_sha256')
                    or hashlib.sha256(wav.read_bytes()).hexdigest()!=row['audio_sha256']):continue
            result[name]=row
        except (OSError,ValueError,TypeError,AttributeError):continue
    return result

def ready_review(source):
    try:
        from v2_single_comparison import load
        result=json.loads((Path(source)/'conversation_review.json').read_text(encoding='utf-8'))
        return load(source,result) is not None
    except (OSError,ValueError,TypeError,KeyError):return False

def select(flow,*,search=False,require_pair=False):
    candidates=[getattr(flow,k,None) for k in ('folder','resume_source','capture_resume_source')]
    identity=dict(getattr(flow,'identity',()) or ())
    if not identity:
        # An unrecognized failed frame cannot erase a previously bound hint.
        identity=next((identity_at(p) for p in candidates[1:] if p and identity_at(p)),None)
    if not identity:return None
    found=[];seen=set()
    def consider(paths):
        for p in paths:
            if not p:continue
            p=Path(p);key=p.resolve()
            if key in seen:continue
            seen.add(key);proofs=records(p,identity)
            if proofs and (not require_pair or len(proofs)==2):found.append((len(proofs),len(proofs)==2 and ready_review(p),p))
    consider(candidates)
    if (not found or max(row[0] for row in found)<2) and search and not getattr(flow,'force_fresh_retest',False):
        from conversation_resume import same_question_recording_sources
        consider(same_question_recording_sources(Path(flow.folder).parent,identity,exclude=flow.folder))
    return max(found,key=lambda row:(row[0],row[1]))[2] if found else None

def retain(app,flow):
    source=select(flow)
    app.conversation_resume_folder=None;app.conversation_capture_resume_folder=None
    if source is None:return None
    ready=ready_review(source)
    if ready:app.conversation_resume_folder=source
    else:app.conversation_capture_resume_folder=source
    log=getattr(flow,'log',None)
    if callable(log):log('recovery_source_retained',source=str(source),attempt=str(flow.folder),ready=ready)
    return source
