"""Restore a v2 capture using identity, raw hash, signal and recorded coverage."""
from pathlib import Path
import json,hashlib,shutil,wave
from v2_policy import COVERAGE_THRESHOLD,coverage

def restore(source,destination,identity,name,total):
    source,destination=Path(source),Path(destination)
    path=source/(name+'.wav');proof=source/(name+'_playback.json')
    if not path.exists() or not proof.exists():return False
    row=json.loads(proof.read_text(encoding='utf-8'))
    if row.get('source')!='host_loopback_v2':return False
    if row.get('identity')!=dict(identity) or row.get('expected_seconds')!=total:return False
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=row.get('audio_sha256'):return False
    measured=coverage(row.get('readings',[]),total)
    if measured!=row.get('coverage') or measured['ratio']<COVERAGE_THRESHOLD:return False
    with wave.open(str(path),'rb') as w:
        if w.getnframes()/w.getframerate()<total*COVERAGE_THRESHOLD:return False
        if not any(w.readframes(w.getnframes())):return False
    candidates=[]
    for folder in source.glob('capture_'+name+'*'):
        raw=folder/'whole.wav';status=folder/'capture_status.json'
        if not raw.exists() or not status.exists():continue
        info=json.loads(status.read_text(encoding='utf-8'))
        if info.get('state')=='saved' and info.get('pcm_peak',0)>0 and hashlib.sha256(raw.read_bytes()).hexdigest()==digest:
            candidates.append(folder)
    if len(candidates)!=1:return False
    destination.mkdir(exist_ok=True,parents=True)
    shutil.copy2(path,destination/path.name);shutil.copy2(proof,destination/proof.name)
    if hashlib.sha256((destination/path.name).read_bytes()).hexdigest()!=digest:return False
    (destination/(name+'_restored.json')).write_text(json.dumps({'source':str(source),'raw_capture':str(candidates[0]),
        'identity':dict(identity),'audio_sha256':digest,'coverage':measured,
        'complete_same_question_recording':row.get('complete_playback_observed') is True},indent=2),encoding='utf-8')
    return True
