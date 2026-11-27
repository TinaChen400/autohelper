"""Archived WAV capture adapter for end-to-end offline partial-repair tests.

The coordinate system is the recording FILE, never an inferred remote player clock.
It does not open a desktop window, seek a web player, or start an audio device.
"""
import hashlib,math,wave
from pathlib import Path
from conversation_partial_capture import Segment

class ArchiveCaptureBackend:
    mapping_kind='archive_file_clock'
    def __init__(self,sources,folder):
        self.sources=sources;self.folder=Path(folder);self.calls=[];self.sequence=0
    def source(self,identity,player,total):
        source=self.sources.get(player)
        if source is None:return None
        if dict(source['identity'])!=dict(identity) or source['total']!=total:
            raise ValueError('Archive identity or file duration mismatch')
        path=Path(source['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=source['sha256']:
            raise ValueError('Archive audio hash changed')
        with wave.open(str(path),'rb') as stream:
            if stream.getsampwidth()!=2 or stream.getcomptype()!='NONE':raise ValueError('Unsupported archive PCM')
            if abs(stream.getnframes()/stream.getframerate()-total)>1e-7:
                raise ValueError('Archive file duration differs from supplied timeline')
        return source
    def clip(self,identity,player,total,start,end,kind):
        source=self.source(identity,player,total)
        if source is None:raise ValueError('Archive source unavailable')
        if not all(math.isfinite(x) for x in (start,end)) or not 0<=start<end<=total:
            raise ValueError('Archive clip range invalid')
        with wave.open(str(source['path']),'rb') as stream:
            rate=stream.getframerate();channels=stream.getnchannels()
            first=round(start*rate);last=round(end*rate)
            if abs(first/rate-start)>1e-7 or abs(last/rate-end)>1e-7:
                raise ValueError('Archive range is not sample aligned')
            stream.setpos(first);pcm=stream.readframes(last-first)
            if len(pcm)!=(last-first)*channels*2:raise ValueError('Archive audio truncated')
        self.folder.mkdir(parents=True,exist_ok=True);self.sequence+=1
        path=self.folder/(player+'_'+kind+'_'+str(self.sequence)+'.wav')
        with path.open('xb') as raw:
            with wave.open(raw,'wb') as stream:
                stream.setnchannels(channels);stream.setsampwidth(2);stream.setframerate(rate);stream.writeframes(pcm)
        return Segment(path,tuple(identity),player,total,start,True)
    def seed_segments(self,identity,player,total):
        source=self.source(identity,player,total)
        if source is None:return None
        return [self.clip(identity,player,total,a,b,'retained') for a,b in source['retained_ranges']]
    def heard_until(self,identity,player,total):
        if self.source(identity,player,total) is None:return 0
        return total
    def capture_verified(self,identity,player,total,start,end):
        self.calls.append({'player':player,'start':start,'end':end})
        return self.clip(identity,player,total,start,end,'replacement')
    def preflight_capture(self,identity,player,total,start,end):
        if self.source(identity,player,total) is None:raise ValueError('Archive source unavailable')
        if not all(math.isfinite(x) for x in (start,end)) or not 0<=start<end<=total:
            raise ValueError('Capture range invalid')
