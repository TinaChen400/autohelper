"""Corroborated passage timing from immutable PCM and the existing full ASR.

No new ASR/model pass and no preference inferred from faster/slower speech.
"""
import hashlib,io,json,re,wave
from pathlib import Path
import numpy as np


def key(text):return re.sub('[^a-z0-9]','',text.lower())


def clean_quote_excerpt(text):
    # A crop may include the first word of the next sentence. Keep a real
    # complete excerpt, rather than printing an orphan "Can" after a period.
    match=re.fullmatch(r'(.+[.!?])\s+(?:Can|Could|And|But|So|The|A|An|I|We|You|He|She|It)',text)
    return match.group(1).rstrip(' .') if match else text


def windows(segments):
    for index in range(len(segments)):
        for size in (1,2,3):
            chunk=segments[index:index+size]
            if len(chunk)!=size:continue
            text=' '.join(s['text'].strip() for s in chunk)
            if 25<=len(text)<=230 and 1<=chunk[-1]['end']-chunk[0]['start']<=22:
                yield {'text':text,'start':chunk[0]['start'],'end':chunk[-1]['end']}


def review(folder,evidence):
    folder=Path(folder)
    source=folder/'rationale_transcript_observation.json'
    expanded=folder/'rationale_transcript_observation_expanded.json'
    if expanded.exists():source=expanded
    if not source.exists():return {'state':'unavailable','observations':[],'reason':'no_observed_transcript'}
    observed=key(' '.join(r['text'] for r in json.loads(source.read_text(encoding='utf-8'))['lines'] if r['score']>=.85))
    no_transcript='thereisnotranscript' in observed
    hashes={};audio={}
    for n in 'AB':
        raw=(folder/(n+'.wav')).read_bytes();hashes[n]=hashlib.sha256(raw).hexdigest()
        with wave.open(io.BytesIO(raw)) as stream:
            if stream.getsampwidth()!=2:raise ValueError('Expected immutable PCM16 recordings')
            audio[n]=(np.frombuffer(stream.readframes(stream.getnframes()),'<i2').reshape(-1,stream.getnchannels()).astype(np.float32).mean(axis=1)/32768,stream.getframerate())
    if hashes!=evidence.get('audio_sha256'):raise ValueError('Passage evidence audio hash mismatch')
    context=evidence.get('conversation_context',{})
    passages={n:list(windows(context.get(n,{}).get('transcription',{}).get('segments',[]))) for n in 'AB'}
    b_index={}
    for b in passages['B']:b_index.setdefault(key(b['text']),[]).append(b)
    def measure(n,segment):
        regions=evidence.get('acoustic_observations',{}).get(n,{}).get('speech_activity',{}).get('regions',[])
        inside=[(max(segment['start'],r['start']),min(segment['end'],r['end'])) for r in regions
                if min(segment['end'],r['end'])>max(segment['start'],r['start'])]
        if not inside:return None
        x,rate=audio[n];quiet=[]
        for (_,a),(b,_) in zip(inside,inside[1:]):
            if b-a<.15:continue
            samples=x[round(a*rate):round(b*rate)];width=max(1,round(rate*.01))
            if len(samples)<width:continue
            energy=np.sqrt(np.mean(samples[:len(samples)//width*width].reshape(-1,width)**2,axis=1))
            near=x[max(0,round((a-.25)*rate)):min(len(x),round((b+.25)*rate))]
            threshold=max(.002,float(np.sqrt(np.mean(near*near)))*.15)
            edges=np.flatnonzero(np.diff(np.r_[False,energy<threshold,False].astype(int))).reshape(-1,2)
            if len(edges):
                lo,hi=max(edges,key=lambda p:p[1]-p[0]);quiet.append({'start':a+lo*.01,'end':a+hi*.01,'seconds':(hi-lo)*.01})
        samples=np.concatenate([x[round(a*rate):round(b*rate)] for a,b in inside])
        width=max(1,round(rate*.05));power=samples[:len(samples)//width*width]
        levels=np.sqrt(np.mean(power.reshape(-1,width)**2,axis=1)) if len(power) else np.array([])
        levels=levels[levels>max(.003,float(np.percentile(levels,90))*.08)] if len(levels) else levels
        level_range=float(20*np.log10(np.percentile(levels,90)/np.percentile(levels,25))) if len(levels)>=12 else None
        return {'start':inside[0][0],'end':inside[-1][1],
                'duration':inside[-1][1]-inside[0][0],
                'sustained_volume_range_db':level_range,
                'longest_quiet':max(quiet,key=lambda g:g['seconds'],default={'seconds':0})}
    observations=[];similarities=[];seen=set()
    for a in passages['A']:
        matches=b_index.get(key(a['text']),[])
        if len(matches)!=1:continue
        b=matches[0];words=a['text'].split();quote=None
        for size in range(min(12,len(words)),3,-1):
            for offset in range(len(words)-size+1):
                candidate=clean_quote_excerpt(' '.join(words[offset:offset+size]).rstrip('.,;:'))
                if len(candidate)<=85 and key(candidate) in observed:quote=candidate;break
            if quote:break
        location_only=False
        if not quote and no_transcript and len(words)>=6:
            # This site explicitly supplies no transcript. Identical full ASR
            # passages locate PCM comparisons only; never publish their words.
            quote=' '.join(words[:12]);location_only=True
            bins=[int(min(2,((s['start']+s['end'])/2)/
                  context[n]['transcription']['source_seconds']*3)) for n,s in [('A',a),('B',b)]]
            if bins[0]!=bins[1]:continue
        if not quote or key(quote) in seen:continue
        measured={n:measure(n,s) for n,s in [('A',a),('B',b)]}
        if any(v is None or v['duration']<1 for v in measured.values()):continue
        durations={n:v['duration'] for n,v in measured.items()}
        slow=max(durations,key=durations.get);fast='B' if slow=='A' else 'A'
        gap={n:v['longest_quiet']['seconds'] for n,v in measured.items()}
        long=max(gap,key=gap.get);short='B' if long=='A' else 'A'
        facts=None;kind=None;strength=0
        if gap[long]>=.55 and gap[long]-gap[short]>=.35:
            kind='passage_pause';strength=gap[long]-gap[short]
            facts={long:'leaves a longer pause here',short:'keeps the phrase closer together'}
        elif durations[slow]-durations[fast]>=.5 and durations[slow]/durations[fast]>=1.18:
            kind='passage_pace';strength=durations[slow]/durations[fast]-1
            facts={slow:'takes more time over this line',fast:'gets through the same line faster'}
        elif all(measured[n]['sustained_volume_range_db'] is not None for n in 'AB'):
            ranges={n:measured[n]['sustained_volume_range_db'] for n in 'AB'}
            varied=max(ranges,key=ranges.get);even='B' if varied=='A' else 'A'
            if ranges[varied]-ranges[even]>=2.5:
                kind='passage_volume';strength=(ranges[varied]-ranges[even])/10
                facts={varied:'changes volume more through this line',even:'keeps the volume more even'}
        if facts:
            seen.add(key(quote));observations.append({'id':'passage_'+str(len(observations)),
                'kind':kind,'phrase':quote,'full_passage':a['text'],'facts':facts,
                'location_only':location_only,
                'bounds':{n:{k:v[k] for k in ('start','end')} for n,v in measured.items()},
                'measurements':measured,'strength':strength,
                'checks':['matching_ASR_location_only' if location_only else 'observed_quote_substring','matching_full_ASR_passage','immutable_PCM_hashes',
                          'independent_low_energy_check' if kind=='passage_pause' else 'speech_activity_edges'],
                'limit':'Timing differences do not establish emotion, mispronunciation, identity, or a correct preference.'})
        elif abs(durations['A']-durations['B'])<=.5 and max(durations.values())/min(durations.values())<=1.12:
            # A good tie does not require manufacturing a defect. This states
            # only matched-passage pace, not equal emotion/authenticity/quality.
            similarities.append({'id':'similar_'+str(len(similarities)),
                'kind':'passage_similar_pace','phrase':quote,'full_passage':a['text'],
                'location_only':location_only,
                'facts':{'A':'takes about the same time over this line','B':'has a similar pace here'},
                'bounds':{n:{k:v[k] for k in ('start','end')} for n,v in measured.items()},
                'measurements':measured,'strength':0,
                'checks':['matching_ASR_location_only' if location_only else 'observed_quote_substring','matching_full_ASR_passage','immutable_PCM_hashes','speech_activity_edges'],
                'limit':'Similar duration supports only similar passage pace, not identical quality or human origin.'})
    from audio_lab.prosody_comment_cues import cues as prosody_cues
    observations.extend(prosody_cues(evidence))
    observations.sort(key=lambda o:o['strength'],reverse=True)
    if not observations:observations=similarities
    result={'state':'measured','audio_sha256':hashes,'observations':observations[:6],
            'additional_ASR_passes':0,'source_recordings_modified':False}
    (folder/'rationale_passage_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
