"""Offline audit of the preserved real B recording failure; no desktop access."""
import hashlib,json,wave
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/conversation_auto/20261127_162438_777756'

def main():
    rows=[json.loads(s) for s in (RUN/'playback_journal.jsonl').read_text(encoding='utf-8').splitlines()]
    b=[r for r in rows if r['player']=='B']
    status=json.loads((RUN/'capture_B_retry_1/capture_status.json').read_text(encoding='utf-8'))
    created=datetime.fromisoformat(status['started_at'])
    ready=next(r for r in b if r['capture_folder'].endswith('capture_B_retry_1'))
    first_running=next(r for r in b if r['capture_folder'].endswith('capture_B_retry_1') and r['control']=='pause')
    recovery=json.loads((RUN/'player_layout_recovery.jsonl').read_text(encoding='utf-8').splitlines()[0])
    pcm=RUN/'capture_B_retry_1/whole.wav'
    with wave.open(str(pcm),'rb') as audio:
        rate=audio.getframerate();channels=audio.getnchannels()
        samples=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').reshape(-1,channels)
    duration=len(samples)/rate
    report={
        'scope':'offline analysis of unchanged online evidence; no new online execution',
        'original_failure_remains_rejected':True,
        'initial_B_recording_seconds':json.loads((RUN/'capture_B/capture_status.json').read_text(encoding='utf-8'))['seconds'],
        'B_already_at_first_post_device_read':next({'current':r['current'],'total':r['total'],'at':r['at']} for r in b if r['control']=='pause'),
        'B_expected_seconds':78,'actual_retry_wav_seconds':duration,
        'idle_seconds_from_recorder_open_to_recovered_zero':round((datetime.fromisoformat(ready['at'])-created).total_seconds(),3),
        'first_running_observation_after_recorder_open_seconds':round((datetime.fromisoformat(first_running['at'])-created).total_seconds(),3),
        'layout_recovery_seconds':recovery['seconds'],
        'zero_state_after_recovery':{k:ready[k] for k in ('current','total','control')},
        'pcm_first_12_seconds_nonzero_samples':int(np.count_nonzero(samples[:12*rate])),
        'explanation':'Retry opened at verified zero, then find() attempted identity/header/navigation before Play. Recorder retained this idle navigation, causing strict total+12 check to reject 113.5 seconds for a 78-second player.',
        'fix':'Fresh bound-row read before B recorder startup; after any reset/device race read the verified zero row instead of find(). Keep the strict duration check; do not trim or accept the original failed WAV.',
        'evidence_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in RUN.rglob('*') if p.is_file()},
        'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('conversation_auto.py','conversation_fast_start.py','conversation_reference.py','tests/test_nov27_live_b_retry_failure.py')},
    }
    out=ROOT/'artifacts/nov27_b_retry_offline';out.mkdir(exist_ok=True)
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('evidence_sha256','source_sha256')},indent=2))

if __name__=='__main__':main()
