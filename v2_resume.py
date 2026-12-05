"""Restore a v2 capture using identity, raw hash, signal and recorded coverage."""
from pathlib import Path
import json,hashlib,shutil,wave
from v2_policy import COVERAGE_THRESHOLD,coverage

def restore(source,destination,identity,name,total,_seen=None):
    source,destination=Path(source),Path(destination)
    seen=set() if _seen is None else set(_seen)
    if source.resolve() in seen or len(seen)>=5:return False
    seen.add(source.resolve())
    path=source/(name+'.wav');proof=source/(name+'_playback.json')
    if not path.exists() or not proof.exists():return False
    row=json.loads(proof.read_text(encoding='utf-8'))
    if row.get('source')!='host_loopback_v2':
        from v2_legacy_capture import restore_chain
        return restore_chain(source,destination,identity,name,total)
    if row.get('identity')!=dict(identity) or row.get('expected_seconds')!=total:return False
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=row.get('audio_sha256'):return False
    measured=coverage(row.get('readings',[]),total)
    if measured!=row.get('coverage') or measured['ratio']<COVERAGE_THRESHOLD:return False
    with wave.open(str(path),'rb') as w:
        if w.getnframes()/w.getframerate()<total*COVERAGE_THRESHOLD:return False
        if not any(w.readframes(w.getnframes())):return False
    prefix=row.get('derived_prefix')
    if prefix:
        original=Path(prefix['source'])
        if not original.exists() or hashlib.sha256(original.read_bytes()).hexdigest()!=prefix['source_sha256']:return False
        original_status=json.loads((original.parent/'capture_status.json').read_text(encoding='utf-8'))
        if original_status.get('audio_zero_monotonic')!=prefix['audio_zero_monotonic']:return False
        if dict(json.loads((original.parent.parent/'identity.json').read_text(encoding='utf-8')))!=dict(identity):return False
        with wave.open(str(original),'rb') as w:
            original_format=(w.getnchannels(),w.getsampwidth(),w.getframerate())
            if not 0<prefix['frame_count']<=w.getnframes():return False
            original_pcm=w.readframes(prefix['frame_count'])
        with wave.open(str(path),'rb') as w:
            if (w.getnchannels(),w.getsampwidth(),w.getframerate())!=original_format or w.readframes(w.getnframes())!=original_pcm:return False
        if hashlib.sha256(original_pcm).hexdigest()!=prefix['prefix_pcm_sha256']:return False
        end=prefix['end_reading'];journal=original.parent.parent/'playback_journal.jsonl'
        observations=[x for x in [json.loads(x) for x in journal.read_text(encoding='utf-8').splitlines()]
                      if x.get('player')==name and x.get('capture_folder')==str(original.parent)]
        if not any(a.get('current')==b.get('current')==end['current'] and b.get('monotonic')==end['monotonic']
                   for a,b in zip(observations,observations[1:])):return False
    candidates=[]
    for folder in source.glob('capture_'+name+'*'):
        raw=folder/'whole.wav';status=folder/'capture_status.json'
        if not raw.exists() or not status.exists():continue
        info=json.loads(status.read_text(encoding='utf-8'))
        if info.get('state')=='saved' and info.get('pcm_peak',0)>0 and hashlib.sha256(raw.read_bytes()).hexdigest()==digest:
            candidates.append(folder)
    if not candidates and (source/(name+'_restored.json')).exists():
        restored=json.loads((source/(name+'_restored.json')).read_text(encoding='utf-8'))
        if restored.get('audio_sha256')!=digest or dict(restored.get('identity',{}))!=dict(identity):return False
        return restore(Path(restored['source']),destination,identity,name,total,_seen=seen)
    if len(candidates)!=1:return False
    destination.mkdir(exist_ok=True,parents=True)
    shutil.copy2(path,destination/path.name);shutil.copy2(proof,destination/proof.name)
    if hashlib.sha256((destination/path.name).read_bytes()).hexdigest()!=digest:return False
    (destination/(name+'_restored.json')).write_text(json.dumps({'source':str(source),'raw_capture':str(candidates[0]),
        'identity':dict(identity),'audio_sha256':digest,'coverage':measured,
        'complete_same_question_recording':row.get('complete_playback_observed') is True},indent=2),encoding='utf-8')
    return True
