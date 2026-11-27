"""Offline partial-capture coordinator and PCM splice validation.

A capture adapter must supply independently verified sample-to-player mapping.
Page OCR times alone MUST NOT set mapping_verified. No UI or recorder is used here.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import math
import wave
import numpy as np
from audio_lab.durable_io import write_json


@dataclass(frozen=True)
class Segment:
    path: Path
    identity: tuple
    player: str
    total: float
    start: float
    mapping_verified: bool = False


def load(segment, identity, player, total):
    if (dict(segment.identity)!=dict(identity) or segment.player!=player
            or segment.total!=total or segment.mapping_verified is not True):
        raise ValueError('Segment identity or verified PCM mapping mismatch')
    if not math.isfinite(segment.start) or segment.start<0:
        raise ValueError('Invalid segment origin')
    with wave.open(str(segment.path),'rb') as stream:
        if stream.getsampwidth()!=2 or stream.getcomptype()!='NONE':
            raise ValueError('Only uncompressed 16-bit PCM is supported')
        rate=stream.getframerate();channels=stream.getnchannels();frames=stream.getnframes()
        if frames>round(total*rate):raise ValueError('PCM exceeds declared duration')
        raw=stream.readframes(frames)
    if rate<=0 or channels not in (1,2) or not frames or len(raw)!=frames*channels*2:
        raise ValueError('Invalid or truncated PCM')
    start=round(segment.start*rate)
    if abs(start/rate-segment.start)>1e-7 or start+frames>round(total*rate):
        raise ValueError('Segment mapping is outside the player timeline')
    pcm=np.frombuffer(raw,dtype='<i2').reshape(-1,channels).copy()
    return rate,channels,start,pcm,hashlib.sha256(raw).hexdigest()


def gaps(mask, rate):
    padded=np.r_[True,mask,True]
    edges=np.flatnonzero(padded[1:]!=padded[:-1])
    return [(int(a),int(b)) for a,b in zip(edges[::2],edges[1::2])]


def materialize(segments, *, identity, player, total):
    if not dict(identity).get('prompt') or not dict(identity).get('run'):
        raise ValueError('Complete question identity required')
    if player not in ('A','B') or not math.isfinite(total) or not 0<total<=600:
        raise ValueError('Invalid player duration')
    prepared=[load(s,identity,player,total) for s in segments]
    if not prepared:raise ValueError('At least one verified original segment required')
    rate,channels=prepared[0][:2];length=round(total*rate)
    pcm=np.zeros((length,channels),dtype='<i2');covered=np.zeros(length,dtype=bool)
    sources=[]
    # Originals remain authoritative; new captures fill only uncovered samples.
    for segment,(sr,ch,start,data,digest) in zip(segments,prepared):
        if (sr,ch)!=(rate,channels):raise ValueError('PCM format differs; no implicit resampling')
        stop=start+len(data);overlap=covered[start:stop]
        # Verify every contiguous overlap, including both sides of a middle repair.
        for left,right in gaps(~overlap,rate):
            if right-left<max(8,round(rate*.25)):
                raise ValueError('Overlap too short to verify alignment')
            oldraw=pcm[start+left:start+right].astype(np.float64)
            newraw=data[left:right].astype(np.float64)
            old=oldraw-oldraw.mean(axis=0);new=newraw-newraw.mean(axis=0)
            energy=np.mean(old*old,axis=0);newenergy=np.mean(new*new,axis=0)
            active=(energy>=16)|(newenergy>=16)
            if not active.any():
                raise ValueError('Silent overlap cannot establish alignment')
            for channel in range(channels):
                error=float(np.mean((oldraw[:,channel]-newraw[:,channel])**2))
                if not active[channel]:
                    if error>4:raise ValueError('Silent channel changed in overlap')
                    continue
                if energy[channel]<16 or newenergy[channel]<16:
                    raise ValueError('One channel lost its overlapping signal')
                a=old[:,channel];b=new[:,channel]
                correlation=float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)))
                if correlation<.995 or error/energy[channel]>.01:
                    raise ValueError('Overlap channel does not match; shifted or changed audio')
        view=pcm[start:stop];view[~overlap]=data[~overlap];covered[start:stop]=True
        sources.append({'path':str(segment.path),'start_sample':start,'frames':len(data),'pcm_sha256':digest})
    return pcm,covered,rate,channels,sources


def repair(segments, capture, *, identity, player, total, output, overlap=2., max_attempts=6, heard_until=None,preflight=None,max_capture_seconds=None):
    """capture(start,end) is an injected adapter. Never silently recapture all audio.

    Failed adapters consume a bounded attempt and original files remain intact.
    Assembly is published only with complete verified sample coverage.
    """
    output=Path(output);manifest=output.with_suffix('.repair.json')
    if output.exists() or manifest.exists():raise FileExistsError('Repair output already exists')
    if not math.isfinite(overlap) or overlap<.25 or not isinstance(max_attempts,int) or max_attempts<1:
        raise ValueError('Invalid repair budget or overlap')
    if max_capture_seconds is not None and (not math.isfinite(max_capture_seconds) or max_capture_seconds<=0):
        raise ValueError('Invalid partial capture chunk duration')
    accepted=list(segments);attempts=[]
    pcm,covered,rate,channels,sources=materialize(accepted,identity=identity,player=player,total=total)
    def save(state,**extra):
        write_json(manifest,{'state':state,'identity':dict(identity),'player':player,'total':total,
            'attempts':attempts,'sources':sources,'missing_sample_ranges':gaps(covered,rate),
            'ready_for_inference':state=='complete','pcm_alignment_verified':state=='complete',**extra})
    save('planning')
    for _ in range(max_attempts):
        missing=gaps(covered,rate)
        if not missing:break
        left,right=missing[0]
        if max_capture_seconds is not None:
            chunk=max(1,round(max_capture_seconds*rate))
            # Grow from existing evidence; a missing opening has its only
            # usable alignment anchor at the right-hand edge.
            if left==0:left=max(left,right-chunk)
            else:right=min(right,left+chunk)
        start=max(0.,left/rate-overlap);end=min(total,right/rate+overlap)
        if start==0 and end==total and covered.any():
            # Reduce padding rather than turn a local gap into a full rerecord.
            start=max(0.,left/rate-.25);end=min(total,right/rate+.25)
            if start==0 and end==total:
                save('blocked_insufficient_overlap');return manifest
        if heard_until is not None and (not math.isfinite(heard_until) or end>heard_until):
            save('blocked_unheard');return manifest
        # If the gap consumes everything, there is no verified content to reuse.
        if start==0 and end==total and not covered.any():
            save('blocked_no_original');return manifest
        if preflight is not None:
            try:
                if preflight(start,end) is False:raise ValueError('Capture preflight declined')
            except Exception as exc:
                save('blocked_preflight',error=str(exc),requested=[start,end]);return manifest
        entry={'requested':[start,end],'state':'requested'};attempts.append(entry);save('capturing')
        try:
            candidate=capture(start,end)
            entry['candidate_path']=str(candidate.path)
            sr,ch,origin,data,_digest=load(candidate,identity,player,total)
            entry['candidate_pcm_sha256']=_digest
            if (sr,ch)!=(rate,channels) or origin>left or origin+len(data)<right:
                raise ValueError('Replacement does not cover the requested gap')
            if origin<round(start*rate) or origin+len(data)>round(end*rate):
                raise ValueError('Replacement exceeded its requested interval')
            if not covered[origin:origin+len(data)].any():
                raise ValueError('Replacement has no PCM overlap with original evidence')
            newpcm,newcovered,_,_,newsources=materialize(accepted+[candidate],identity=identity,player=player,total=total)
            if newsources[:len(sources)]!=sources:
                raise ValueError('Original evidence changed during repair')
            if np.count_nonzero(newcovered)<=np.count_nonzero(covered):raise ValueError('No coverage gained')
            accepted.append(candidate);pcm,covered,sources=newpcm,newcovered,newsources
            entry['state']='accepted'
        except Exception as exc:
            entry.update(state='rejected',error=type(exc).__name__+': '+str(exc))
        save('partial')
    if not covered.all():save('exhausted');return manifest
    # A root clip that is silent everywhere is not usable evidence.
    if not np.any(pcm):save('blocked_silent');return manifest
    try:
        with output.open('xb') as raw:
            with wave.open(raw,'wb') as stream:
                stream.setnchannels(channels);stream.setsampwidth(2);stream.setframerate(rate)
                stream.writeframes(pcm.tobytes())
            from audio_lab.durable_io import checkpoint
            checkpoint(raw)
    except OSError as exc:
        save('output_failed',error=str(exc),output=str(output))
        raise
    save('complete',output=str(output),output_pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
         note='Verified adapter mappings plus PCM overlap checks; no resampling or duplicated overlap.')
    return manifest
