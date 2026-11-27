"""Align a new raw partial capture to verified existing PCM, without UI APIs.

Coarse clocks constrain search only. Unique waveform matching establishes the
sample offset; silent/ambiguous matches never become verified mappings.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib,math,wave
import numpy as np
from conversation_partial_capture import Segment,load,materialize

@dataclass(frozen=True)
class RawCapture:
    path: Path
    identity: tuple
    player: str
    total: float
    estimated_origin: float
    uncertainty: float = 3.


def correlations(signal,template):
    signal=np.asarray(signal,dtype=np.float64);template=np.asarray(template,dtype=np.float64)
    template=template-template.mean();m=len(template);n=len(signal)
    if m<8 or n<m or np.mean(template*template)<16:raise ValueError('Insufficient informative PCM anchor')
    fft=1<<(n+m-2).bit_length()
    numerator=np.fft.irfft(np.fft.rfft(signal,fft)*np.fft.rfft(template[::-1],fft),fft)[m-1:n]
    sums=np.r_[0.,np.cumsum(signal)];squares=np.r_[0.,np.cumsum(signal*signal)]
    energy=squares[m:]-squares[:-m]-(sums[m:]-sums[:-m])**2/m
    denom=np.sqrt(np.maximum(energy,0)*np.sum(template*template))
    return np.divide(numerator,denom,out=np.zeros_like(numerator),where=denom>1e-9)


def align_capture(raw,seeds,*,identity,player,total,start,end,output):
    if dict(raw.identity)!=dict(identity) or raw.player!=player or raw.total!=total:
        raise ValueError('Raw capture identity mismatch')
    if (not all(math.isfinite(x) for x in (start,end,raw.estimated_origin,raw.uncertainty))
            or not 0<=start<end<=total or not 0<=raw.uncertainty<=5):raise ValueError('Invalid bounded alignment search')
    prepared=[load(s,identity,player,total) for s in seeds]
    if not prepared:raise ValueError('No verified anchor recording')
    rate,channels=prepared[0][:2]
    original_hash=hashlib.sha256(Path(raw.path).read_bytes()).hexdigest()
    with wave.open(str(raw.path),'rb') as stream:
        if (stream.getframerate(),stream.getnchannels(),stream.getsampwidth(),stream.getcomptype())!=(rate,channels,2,'NONE'):
            raise ValueError('Raw capture PCM format mismatch')
        n=stream.getnframes()
        if n>2_000_000:raise ValueError('Raw alignment exceeds bounded memory budget')
        content=stream.readframes(n)
    if len(content)!=n*channels*2:raise ValueError('Truncated raw capture')
    pcm=np.frombuffer(content,dtype='<i2').reshape(-1,channels)
    # Rank short anchors from overlap with already trusted portions only.
    anchors=[];width=max(8,round(rate*.5));step=max(1,width//4)
    for seed,(sr,ch,origin,data,digest) in zip(seeds,prepared):
        if (sr,ch)!=(rate,channels):raise ValueError('Anchor format mismatch')
        left=max(origin,round(start*rate));right=min(origin+len(data),round(end*rate))
        for position in range(left,right-width+1,step):
            block=data[position-origin:position-origin+width].astype(np.float64)
            energies=block.var(axis=0);channel=int(np.argmax(energies))
            if energies[channel]>=16:anchors.append((float(energies[channel]),position,channel,block[:,channel]))
    if not anchors:raise ValueError('No non-silent overlap anchor')
    anchors.sort(key=lambda x:x[0],reverse=True);solutions=[]
    for _,position,channel,template in anchors[:4]:
        lower=max(0,math.ceil(position-(raw.estimated_origin+raw.uncertainty)*rate))
        upper=min(n-width,math.floor(position-(raw.estimated_origin-raw.uncertainty)*rate))
        if upper<lower:continue
        scores=correlations(pcm[lower:upper+width,channel],template)
        peak=int(np.argmax(scores));best=float(scores[peak])
        excluded=scores.copy();radius=max(1,round(rate*.1))
        excluded[max(0,peak-radius):min(len(scores),peak+radius+1)]=-1
        runner=float(excluded.max()) if len(scores)>1 else -1
        if best<.995 or best-runner<.02:continue
        solutions.append((position-(lower+peak),best,runner,position))
    if not solutions:raise ValueError('No unique PCM alignment; clocks alone are insufficient')
    origins={s[0] for s in solutions}
    if len(origins)!=1:raise ValueError('Independent overlap anchors disagree')
    origin=origins.pop();first=round(start*rate)-origin;last=round(end*rate)-origin
    if not 0<=first<last<=n:raise ValueError('Aligned recording does not contain the full requested interval')
    if hashlib.sha256(Path(raw.path).read_bytes()).hexdigest()!=original_hash:
        raise ValueError('Raw capture changed during alignment')
    output=Path(output)
    with output.open('xb') as target:
        with wave.open(target,'wb') as stream:
            stream.setnchannels(channels);stream.setsampwidth(2);stream.setframerate(rate)
            stream.writeframes(pcm[first:last].tobytes())
    segment=Segment(output,tuple(identity),player,total,start,True)
    # Verify all channels and every overlap, not just the correlation anchor.
    from audio_lab.durable_io import write_json
    report={'raw_path':str(raw.path),'raw_sha256':original_hash,
        'origin_sample':origin,'trim_frames':[first,last],'anchors':solutions,
        'sample_rate':rate,'scope':'PCM_to_existing_verified_recording','live_page_clock_calibrated':False}
    try:materialize(list(seeds)+[segment],identity=identity,player=player,total=total)
    except Exception as exc:
        write_json(output.with_suffix('.alignment.json'),{**report,'state':'rejected','error':str(exc)})
        raise
    write_json(output.with_suffix('.alignment.json'),{**report,'state':'accepted'})
    return segment

class ContentAlignedBackend:
    def __init__(self,seeds,producer,folder,heard_limits,*,mapping_kind):
        if mapping_kind not in ('archive_file_clock','player_clock_verified'):raise ValueError('Explicit verified clock domain required')
        self.seeds={name:list(parts) for name,parts in seeds.items()};self.producer=producer;self.folder=Path(folder);self.heard_limits=heard_limits
        self.mapping_kind=mapping_kind;self.sequence=0
    def seed_segments(self,identity,player,total):
        seeds=self.seeds.get(player)
        if seeds is None:return None
        for segment in seeds:load(segment,identity,player,total)
        return list(seeds)
    def heard_until(self,identity,player,total):return self.heard_limits.get(player,0)
    def preflight_capture(self,identity,player,total,start,end):
        if end>self.heard_until(identity,player,total):raise ValueError('Requested region not heard')
        if not self.seed_segments(identity,player,total):raise ValueError('Verified roots missing')
        preflight=getattr(self.producer,'preflight',None)
        if callable(preflight):preflight(identity,player,total,start,end)
    def capture_verified(self,identity,player,total,start,end):
        self.preflight_capture(identity,player,total,start,end)
        raw=self.producer(identity,player,total,start,end)
        self.folder.mkdir(parents=True,exist_ok=True);self.sequence+=1
        segment=align_capture(raw,self.seeds[player],identity=identity,player=player,total=total,
            start=start,end=end,output=self.folder/(player+'_aligned_'+str(self.sequence)+'.wav'))
        self.seeds[player].append(segment)
        return segment
