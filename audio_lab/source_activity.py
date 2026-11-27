"""Use the already installed Silero VAD to reject non-speech source evidence."""
import numpy as np


def speech_evidence(audio):
    from faster_whisper.vad import VadOptions,get_speech_timestamps
    peak=float(np.max(np.abs(audio))) if len(audio) else 0.
    if peak<1e-6:return {'speech_fraction':0.,'regions':[],'provider':'local_Silero_VAD_v6'}
    rms=float(np.sqrt(np.mean(audio**2)))
    gain=min(.95/peak,.08/max(rms,1e-9))
    normalized=(audio*gain).astype(np.float32)
    rows=get_speech_timestamps(normalized,VadOptions(threshold=.5,min_speech_duration_ms=250,
        min_silence_duration_ms=100,speech_pad_ms=0),sampling_rate=16000)
    regions=[{'start':row['start']/16000,'end':row['end']/16000} for row in rows]
    return {'speech_fraction':sum(row['end']-row['start'] for row in rows)/len(audio),
            'regions':regions,'provider':'local_Silero_VAD_v6','volume_normalization_gain':gain}


def guard_candidate(result,evidence):
    result=dict(result)
    if evidence['speech_fraction']<.3:
        result.update(judgment='Unknown',reason='insufficient_speech_for_source_detection')
    elif result.get('judgment')=='AI':
        for window in result.get('supporting_windows',[]):
            overlap=sum(max(0.,min(window['end'],r['end'])-max(window['start'],r['start'])) for r in evidence['regions'])
            if overlap/max(.001,window['end']-window['start'])<.5:
                result.update(judgment='Unknown',reason='synthetic_cue_not_supported_by_speech_activity')
                break
    result['speech_evidence']=evidence
    return result
