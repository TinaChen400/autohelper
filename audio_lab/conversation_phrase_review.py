"""Bounded word-local prosody evidence, corroborated by the observed transcript.

Pitch is descriptive evidence, not pronunciation/emotion correctness or a vote.
"""
import hashlib,json,re,time,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def key(text):return re.sub('[^a-z0-9]','',text.lower())


def review(folder,alignment=None):
    from audio_lab.localized_delivery import align_recordings
    from audio_lab.torch_asr import read_wav,resample
    import librosa
    folder=Path(folder);began=time.monotonic()
    source=json.loads((folder/'rationale_transcript_observation.json').read_text(encoding='utf-8'))
    observed=key(' '.join(row['text'] for row in source['lines'] if row['score']>=.85))
    hashes={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'}
    # A comment needs one corroborated example, not a second full transcription.
    # Preserve the original WAVs; this optional pass covers the opening only.
    audio={n:resample(*read_wav(folder/(n+'.wav'))) for n in 'AB'}
    window=15 if max(len(x) for x in audio.values())>45*16000 else 30
    alignment=alignment or align_recordings(folder,max_seconds=window)
    words={n:alignment[n]['words'] for n in 'AB'};observations=[]
    for index,a in enumerate(words['A']):
        if not a['text'].endswith('?') or a.get('probability',0)<.95:continue
        start=index
        while start>0 and not re.search('[.!?]$',words['A'][start-1]['text']):start-=1
        phrase=' '.join(w['text'] for w in words['A'][start:index+1])
        # ASR may render "want to" as "wanna". Quote only the exact shared
        # suffix corroborated by the visible transcript; do not correct words.
        while key(phrase) not in observed and index-start+1>4:
            start+=1;phrase=' '.join(w['text'] for w in words['A'][start:index+1])
        if not 4<=index-start+1<=18 or key(phrase) not in observed:continue
        preceding=[key(w['text']) for w in words['A'][max(start,index-4):index+1]]
        matches=[j for j,b in enumerate(words['B']) if b.get('probability',0)>=.95
                 and [key(w['text']) for w in words['B'][max(0,j-len(preceding)+1):j+1]]==preceding]
        if len(matches)!=1:continue
        pair={'A':a,'B':words['B'][matches[0]]};measures={}
        for n,w in pair.items():
            if not .12<=w['end']-w['start']<=.8:break
            x=audio[n][round(w['start']*16000):round(w['end']*16000)]
            if len(x)<1000 or float(np.sqrt(np.mean(x*x)))<.003:break
            rises=[]
            for size in (512,1024):
                pitches=librosa.yin(x,fmin=70,fmax=500,sr=16000,frame_length=size,hop_length=80)
                q=max(1,len(pitches)//4)
                rises.append(float(12*np.log2(np.median(pitches[-q:])/np.median(pitches[:q]))))
            if not all(np.isfinite(rises)) or abs(rises[0]-rises[1])>1.5:break
            measures[n]={'word':w,'rise_semitones_by_window':rises}
        if len(measures)!=2:continue
        rises={n:float(np.mean(v['rise_semitones_by_window'])) for n,v in measures.items()}
        if min(rises.values())<1 or max(rises.values())<6 or abs(rises['A']-rises['B'])<3:continue
        restrained=min(rises,key=rises.get)
        observations.append({'kind':'question_word_pitch_rise','phrase':phrase,
            'word':a['text'],'more_restrained':restrained,'measurements':measures,
            'checks':['observed_transcript_substring','matching_ASR_context','word_probability_over_0.95',
                      'two_pitch_windows_agree'],'limit':'No emotion, pronunciation error or universal preference inferred.'})
    if hashes!={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'}:
        raise RuntimeError('录音已变化，未复用局部分析。')
    result={'state':'measured','audio_sha256':hashes,'observations':observations,
            'elapsed_seconds':round(time.monotonic()-began,3),'source_recordings_modified':False,
            'analysis_scope':f'first_{window}_seconds_only_not_full_audio_quality_review'}
    (folder/'rationale_phrase_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args()
    review(args.folder)
