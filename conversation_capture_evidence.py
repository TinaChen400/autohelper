"""Conservative page-clock coverage planning; never approves PCM splicing."""
import math
import wave

import numpy as np


def capture_duration(path, name, total):
    """Measure a WAV and discount digital silence before native reference playback."""
    with wave.open(str(path),'rb') as audio:
        rate=audio.getframerate()
        seconds=audio.getnframes()/rate
        leading=0.0
        if name in ('Reference1','Reference2') and seconds>total+12 and audio.getsampwidth()==2:
            # Inspect only the existing padding allowance. Background audio or
            # quiet speech with nonzero PCM is still counted against the limit.
            prefix=np.frombuffer(audio.readframes(12*rate),dtype='<i2')
            nonzero=np.flatnonzero(prefix)
            if len(nonzero):
                leading=(int(nonzero[0])//audio.getnchannels())/rate
    return seconds,leading


def recovery_plan(rows, *, identity, player, total, capture_folder, overlap=2.0):
    if not math.isfinite(total) or total <= 0:
        raise ValueError('Invalid duration')
    if not math.isfinite(overlap) or overlap<0:
        raise ValueError('Invalid overlap')
    expected=dict(identity or ())
    if not expected.get('prompt') or not expected.get('run'):
        raise ValueError('Complete question identity required')
    if not capture_folder:
        raise ValueError('Capture source required')
    if player not in ('A','B'):
        raise ValueError('Invalid player')
    spans=[];previous=None;rejected=0
    for row in rows:
        if not isinstance(row,dict):
            previous=None;rejected+=1;continue
        try:
            valid=(dict(row.get('identity') or ())==expected and row.get('player')==player
                   and row.get('total')==total and row.get('capture_folder')==capture_folder
                   and row.get('control')=='pause')
            current=float(row['current']);clock=float(row['monotonic'])
            valid=valid and all(math.isfinite(v) for v in (current,clock)) and 0<=current<=total
        except (KeyError,TypeError,ValueError):valid=False
        if not valid:
            previous=None;rejected+=1;continue
        if previous is not None:
            before,stamp=previous;delta=current-before;wall=clock-stamp
            if 0<delta and 0<wall<=3 and abs(delta-wall)<=1.5:
                spans.append((before,current))
        previous=(current,clock)
    merged=[]
    for start,end in sorted(spans):
        if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
        else:merged.append([start,end])
    missing=[];cursor=0.0
    for start,end in merged:
        if start>cursor:missing.append([cursor,start])
        cursor=max(cursor,end)
    if cursor<total:missing.append([cursor,float(total)])
    requests=[]
    for start,end in missing:
        padded=[max(0.0,start-overlap),min(float(total),end+overlap)]
        if requests and padded[0]<=requests[-1][1]:requests[-1][1]=max(requests[-1][1],padded[1])
        else:requests.append(padded)
    return {'identity':expected,'player':player,'total':total,'capture_folder':capture_folder,
            'observed_page_intervals':merged,'unverified_page_intervals':missing,
            'proposed_replay_intervals':requests,'rejected_observations':rejected,
            'pcm_alignment_verified':False,'ready_for_inference':False,
            'note':'Page-clock observations only; retain original audio and verify PCM alignment before any splice.'}
