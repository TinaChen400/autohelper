"""Bridge original capture evidence without weakening question or WAV checks."""
import json
import hashlib
from pathlib import Path
from v2_policy import coverage

def restore_chain(source,destination,identity,name,total):
    """A copied original capture must still lead to its verified raw WAV."""
    current=Path(source);seen=set();digest=None;followed=False
    for _ in range(5):
        if current.resolve() in seen:return False
        seen.add(current.resolve())
        proof=json.loads((current/(name+'_playback.json')).read_text(encoding='utf-8'))
        if playback_identity(current,proof)!=dict(identity):return False
        actual=hashlib.sha256((current/(name+'.wav')).read_bytes()).hexdigest()
        if digest is not None and digest!=actual:return False
        digest=actual
        path=current/(name+'_restored.json')
        if not path.exists():
            if not followed:return False
            from conversation_resume import restore_recording
            return restore_recording(current,destination,identity,name,total)
        receipt=json.loads(path.read_text(encoding='utf-8'))
        if dict(receipt.get('identity',{}))!=dict(identity) or receipt.get('audio_sha256')!=digest:return False
        current=Path(receipt['source']);followed=True
    return False

def playback_identity(source, proof):
    saved=dict(json.loads((Path(source)/'identity.json').read_text(encoding='utf-8')))
    embedded=proof.get('identity')
    if embedded is not None and dict(embedded)!=saved:
        raise RuntimeError('v2 录音内外题号冲突，保留现场')
    return saved

def measured_coverage(folder,name,identity):
    try:return _measured_coverage(folder,name,identity)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise RuntimeError('v2 录音恢复证据缺失或损坏；已保留录音，未猜测覆盖率。'+str(exc)) from exc

def _measured_coverage(folder,name,identity):
    folder=Path(folder)
    proof=json.loads((folder/(name+'_playback.json')).read_text(encoding='utf-8'))
    if 'coverage' in proof:return proof['coverage']
    if playback_identity(folder,proof)!=dict(identity):
        raise RuntimeError('v2 原版录音题号不一致')
    receipt_path=folder/(name+'_restored.json')
    if receipt_path.exists():receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
    else:
        general=folder/'restored_evidence.json'
        if not general.exists():raise RuntimeError('v2 录音恢复记录缺失；已保留录音，未猜测覆盖率。')
        receipt=json.loads(general.read_text(encoding='utf-8'))
        if receipt.get('same_question_verified') is not True:
            raise RuntimeError('v2 通用恢复记录未确认同题，保留录音。')
        current_hash=hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest()
        source=Path(receipt['source'])
        if (receipt.get('audio_sha256',{}).get(name)!=current_hash
                or hashlib.sha256((source/(name+'.wav')).read_bytes()).hexdigest()!=current_hash
                or playback_identity(source,proof)!=dict(identity)
                or json.loads((source/(name+'_playback.json')).read_text(encoding='utf-8'))!=proof):
            raise RuntimeError('v2 通用恢复记录与实际录音或播放证据不一致，保留现场。')
    source=Path(receipt['source'])
    if playback_identity(source,proof)!=dict(identity):
        raise RuntimeError('v2 原版录音题号不一致')
    from conversation_resume import restore_recording
    # Revalidate raw capture hash, signal, duration and complete page clocks.
    if not restore_recording(source,folder,identity,name,proof['expected_seconds']):
        raise RuntimeError('v2 原版录音原始证据未通过核验')
    return coverage(proof['readings'],proof['expected_seconds'])
