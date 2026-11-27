"""Locate comparative mid-phrase interruptions in actual A/B PCM recordings.

Word timestamps locate hypotheses. Independent VAD and energy measurements
confirm the interruption. MOS, transcript sentiment and saved votes are unused.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

VERSION='localized-midphrase-v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


IMPLEMENTATION_SHA256=digest(__file__)


def word_key(text):
    return re.sub(r'[^a-z0-9]','',text.lower())


def align_recordings(folder,max_seconds=None):
    from faster_whisper import WhisperModel
    model=WhisperModel(str(Path(__file__).resolve().parent/'models/whisper-turbo'),
        device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    results={}
    for name in ('A','B'):
        if (folder/'STOP_ANALYSIS').exists():raise RuntimeError('用户已停止分析')
        source=str(folder/f'{name}.wav')
        if max_seconds is not None:
            from audio_lab.torch_asr import read_wav,resample
            source=resample(*read_wav(folder/f'{name}.wav'))[:round(max_seconds*16000)]
        segments,info=model.transcribe(source,language='en',beam_size=3,
            word_timestamps=True,condition_on_previous_text=False,vad_filter=False)
        rows=list(segments)
        results[name]={'text':' '.join(s.text.strip() for s in rows),
            'words':[{'text':w.word.strip(),'start':w.start,'end':w.end,'probability':w.probability}
                     for segment in rows for w in segment.words or []],
            'source_seconds':info.duration,'method':'whisper-large-v3-turbo-CT2-DTW'}
    return results


def pauses(audio,words,regions):
    """Locate VAD gaps independently of DTW, which can absorb silence in a word."""
    observations={}
    for left_region,right_region in zip(regions,regions[1:]):
        a,b=left_region['end'],right_region['start']
        if b-a<.1:continue
        mid=(a+b)/2;index=None
        for i,word in enumerate(words):
            if word.get('start') is None or word.get('end') is None:continue
            if word['start']<=mid<=word['end']:
                index=i-1;break
            if i+1<len(words) and word['end']<=mid<=words[i+1]['start']:
                index=i;break
        if index is None or not 0<=index<len(words)-1:continue
        if re.search(r'[,;:.!?\u2026\u2014-][\"\x27)]*$',words[index]['text']):continue
        # VAD edges are approximate. Require an independent contiguous low-RMS
        # run inside them; do not label a whole VAD gap as measured silence.
        start=round(a*16000);stop=round(b*16000)
        x=audio[start:stop];width=160
        if len(x)<width:continue
        frames=x[:len(x)//width*width].reshape(-1,width)
        rms=np.sqrt(np.mean(frames*frames,axis=1))
        nearby=audio[max(0,start-4000):min(len(audio),stop+4000)]
        reference=float(np.sqrt(np.mean(nearby*nearby)))
        quiet=rms<max(.002,reference*.15)
        changes=np.diff(np.r_[False,quiet,False].astype(int))
        runs=list(zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)))
        if not runs:continue
        lo,hi=max(runs,key=lambda r:r[1]-r[0]);a=start/16000+lo*.01;b=start/16000+hi*.01
        if b-a<.1:continue
        observed={'start':round(a,3),'end':round(b,3),'seconds':round(b-a,3),
                  'rms':float(np.sqrt(np.mean(frames[lo:hi]**2)))}
        if observed['seconds']>observations.get(index,{}).get('seconds',0):observations[index]=observed
    return observations


def compare_local(audio,alignment,activity,target_text):
    from difflib import SequenceMatcher
    keys={n:[word_key(w['text']) for w in alignment[n]['words']] for n in ('A','B')}
    target_chars=word_key(target_text)
    matches={n:SequenceMatcher(None,target_chars,''.join(keys[n]),autojunk=False) for n in keys}
    reference=max(matches,key=lambda n:matches[n].ratio())
    if not target_chars or matches[reference].ratio()<.95:
        return {'state':'needs_review','reason':'word_alignment_or_target_mismatch','observations':[]}
    # OCR spaces may split therapy/cure, or join words around an em dash.
    # Minor OCR mistakes may exist elsewhere in the paragraph. Every quoted
    # candidate must still match an exact target substring; never correct a
    # questionable word using ASR and then claim its pronunciation was judged.
    punctuation=set();offset=0
    for char in target_text:
        offset+=len(word_key(char))
        if char in ',;:.!?\u2026\u2014-':
            for block in matches[reference].get_matching_blocks():
                if block.a<=offset<=block.a+block.size:
                    punctuation.add(block.b+offset-block.a);break
    reference_words=[dict(w) for w in alignment[reference]['words']]
    offset=0
    for word in reference_words:
        offset+=len(word_key(word['text']))
        if offset in punctuation:word['text']+=','
    blocks=SequenceMatcher(None,keys['A'],keys['B'],autojunk=False).get_matching_blocks()
    observations=[];matched=0
    for start_a,start_b,size in blocks:
        if size<4:continue
        starts={'A':start_a,'B':start_b}
        subset={n:{'words':alignment[n]['words'][starts[n]:starts[n]+size]} for n in ('A','B')}
        text=' '.join(w['text'] for w in reference_words[starts[reference]:starts[reference]+size])
        result=_compare_aligned(audio,subset,activity,text)
        if result.get('reason')=='unreliable_word_timestamps':continue
        matched+=size
        observations.extend(o for o in result['observations'] if word_key(o['phrase']) in target_chars)
    winners={o['more_continuous'] for o in observations}
    return {'state':'supported' if observations and len(winners)==1 else 'needs_review',
            'reason':'conflicting_local_flow_cues' if len(winners)>1 else
                     'localized_comparative_interruption' if observations else 'no_clear_localized_difference',
            'matched_word_count':matched,'observations':sorted(observations,key=lambda o:o['pause']['seconds'],reverse=True)}


def _compare_aligned(audio,alignment,activity,target_text):
    words={n:alignment[n]['words'] for n in ('A','B')}
    keys={n:[word_key(w['text']) for w in words[n]] for n in words}
    target=[word_key(w) for w in target_text.split()]
    if not target or keys['A']!=keys['B'] or keys['A']!=target:
        return {'state':'needs_review','reason':'word_alignment_or_target_mismatch','observations':[]}
    for name in words:
        previous=0.
        for word in words[name]:
            a,b=word.get('start'),word.get('end')
            if a is None or b is None or not np.isfinite([a,b]).all() or not 0<=a<b<=len(audio[name])/16000+.05 or a<previous-.04:
                return {'state':'needs_review','reason':'unreliable_word_timestamps','observations':[]}
            previous=b
    measured={n:pauses(audio[n],words[n],activity[n]['regions']) for n in words}
    observations=[]
    for name,other in (('A','B'),('B','A')):
        for index,gap in measured[name].items():
            # A large mid-phrase break is a comparative flow cue, not proof of
            # a wrong phoneme/emotion. Natural punctuation pauses are excluded.
            if re.search(r'[,;:.!?\u2026\u2014-]',target_text.split()[index]):continue
            local_indices=range(index,index+2)
            if any(words[n][i].get('probability',0)<.7 for n in words for i in local_indices):continue
            counterpart=max([v['seconds'] for k,v in measured[other].items() if abs(k-index)<=1]+[0.])
            if gap['seconds']<.6 or counterpart>.25 or gap['seconds']-counterpart<.45:continue
            phrase=' '.join(w['text'] for w in words[name][max(0,index-1):min(len(target),index+3)])
            observations.append({'kind':'mid_phrase_pause','less_fluent':name,'more_continuous':other,
                'phrase':phrase,'after_word':words[name][index]['text'],'word_index':index,
                'bounds':{n:[words[n][max(0,index-1)]['start'],words[n][min(len(target)-1,index+2)]['end']] for n in words},
                'pause':gap,'counterpart_pause_seconds':round(counterpart,3),
                'checks':['independent_word_alignment','punctuation_excluded','silero_vad_gap','low_energy_gap'],
                'scope':'comparative_phrase_flow_not_phoneme_or_emotion_judgment'})
    winners={o['more_continuous'] for o in observations}
    if len(winners)>1:return {'state':'needs_review','reason':'conflicting_local_flow_cues','observations':observations}
    return {'state':'supported' if observations else 'needs_review',
            'reason':'localized_comparative_interruption' if observations else 'no_clear_localized_difference',
            'observations':sorted(observations,key=lambda o:o['pause']['seconds'],reverse=True)}


def review(folder):
    from audio_lab.torch_asr import read_wav,resample
    from audio_lab.source_activity import speech_evidence
    from audio_lab.durable_io import write_json
    folder=Path(folder);started=time.monotonic()
    hashes={n:digest(folder/f'{n}.wav') for n in ('A','B')}
    context=json.loads((folder/'task_context.json').read_text(encoding='utf-8'))
    target=context.get('target_text','')
    alignment=align_recordings(folder)
    audio={n:resample(*read_wav(folder/f'{n}.wav')) for n in ('A','B')}
    activity={n:speech_evidence(x) for n,x in audio.items()}
    result=compare_local(audio,alignment,activity,target)
    if any(digest(folder/f'{n}.wav')!=hashes[n] for n in hashes):raise RuntimeError('分析期间本题录音已变化')
    result.update(version=VERSION,audio_sha256=hashes,target_text=target,
        alignment=alignment,speech_activity=activity,elapsed_seconds=time.monotonic()-started,
        model_scores_used=False,source_recordings_uploaded=False,
        implementation_sha256=IMPLEMENTATION_SHA256,
        limitations=['Only independently located mid-phrase interruptions are supported.',
                    'No phoneme correctness, emotion or stress judgment is inferred.'])
    write_json(folder/'localized_delivery.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args()
    try:
        result=review(args.folder)
        print(json.dumps({k:v for k,v in result.items() if k not in ('alignment','speech_activity')},ensure_ascii=True))
    except Exception as exc:
        from audio_lab.durable_io import write_json
        write_json(args.folder/'localized_delivery.json',{'state':'needs_review','reason':str(exc),'observations':[]})
        raise
