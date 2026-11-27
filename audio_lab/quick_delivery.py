"""Small PCM measurements, without phoneme or perceptual-quality inference."""
import hashlib
import json
from pathlib import Path
import wave

import numpy as np


def level_range_db(energy):
    """Measure sustained RMS contrast, excluding quiet and isolated frames."""
    block_size=5
    blocks=energy[:len(energy)//block_size*block_size].reshape(-1,block_size)
    floor=max(.003,float(np.percentile(energy,90))*.05)
    active=blocks[np.count_nonzero(blocks>=floor,axis=1)>=4]
    if len(active)<12:
        return None
    levels=np.sqrt(np.mean(active**2,axis=1))
    low,high=np.percentile(levels,[25,90])
    return float(20*np.log10(high/low))


def measure(path):
    raw=Path(path).read_bytes()
    import io
    with wave.open(io.BytesIO(raw),'rb') as stream:
        rate=stream.getframerate();channels=stream.getnchannels()
        if stream.getsampwidth()!=2 or channels not in (1,2) or not rate:
            raise ValueError('Unsupported PCM format')
        duration=stream.getnframes()/rate
        if not .2<=duration<=300:raise ValueError('Recording duration outside bound')
        pcm=np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2')
        if len(pcm)!=round(duration*rate)*channels:raise ValueError('Incomplete PCM')
    samples=pcm.astype(np.float32).reshape(-1,channels)/32768
    size=max(1,round(rate*.02));count=len(samples)//size
    energy=np.sqrt(np.mean(samples[:count*size].reshape(count,size,channels)**2,axis=(1,2)))
    peak=float(np.max(energy))
    if peak<.001:raise ValueError('No measurable signal')
    quiet=energy<min(.003,peak*.04)
    edges=np.flatnonzero(np.diff(np.r_[False,quiet,False].astype(int))).reshape(-1,2)
    internal=[(end-start)*size/rate for start,end in edges if start>0 and end<count]
    gaps=[seconds for seconds in internal if seconds>=.35]
    delivery_gaps=[seconds for seconds in internal if seconds>=.18]
    return {'duration':round(duration,2),'internal_quiet_gaps':len(gaps),
            'longest_quiet_gap':round(max(gaps,default=0),2),
            'quiet_gap_fraction':sum(delivery_gaps)/duration,
            'typical_quiet_gap':float(np.median(delivery_gaps)) if len(delivery_gaps)>=3 else None,
            'level_range_db':level_range_db(energy),
            'clipped_fraction':float(np.mean(np.abs(samples)>=.999)),
            'sha256':hashlib.sha256(raw).hexdigest()}


def load_timing_evidence(flow):
    folder=getattr(flow,'audio_folder',None)
    if not folder:raise ValueError('No current recordings')
    folder=Path(folder)
    context=json.loads((folder/'task_context.json').read_text(encoding='utf-8'))
    try:timing={name:measure(folder/f'{name}.wav') for name in ('A','B')}
    except wave.Error as exc:raise ValueError('Unreadable WAV') from exc
    hashes={name:data.pop('sha256') for name,data in timing.items()}
    for name in timing:
        if hashlib.sha256((folder/f'{name}.wav').read_bytes()).hexdigest()!=hashes[name]:
            raise ValueError('Recording changed during measurements')
    return {'state':'measured','target_text':context.get('target_text',''),
            'audio_sha256':hashes,'timing':timing,'observations':[]}
