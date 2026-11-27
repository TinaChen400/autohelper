"""Objective style subannotations; subjective requirements remain unlabelled."""
import re
import numpy as np
from audio_lab.style_review import tempo_evidence


def pace_direction(instructions):
    # Only an explicit simple pace-only request qualifies for this narrow
    # evaluator. A long persona specification cannot be reduced to speed.
    text=instructions.strip().lower().rstrip('.!')
    if re.fullmatch(r'speak (?:very )?slowly(?: and deliberately)?',text):return 'slow'
    if re.fullmatch(r'speak (?:very )?quickly(?: and briskly)?',text):return 'fast'
    return None


def measured_pace_choice(instructions,measurements,*,same_content_verified=False,minimum_ratio=1.15):
    direction=pace_direction(instructions)
    if not direction or not same_content_verified:return 'Unknown'
    values={n:measurements[n]['speech_extent_seconds'] for n in 'AB'}
    if not all(np.isfinite(v) and v>0 for v in values.values()):return 'Unknown'
    if max(values.values())/min(values.values())<minimum_ratio:return 'Unknown'
    slower=max(values,key=values.get);faster=min(values,key=values.get)
    return slower if direction=='slow' else faster


def annotate_waveform(audio):
    import librosa
    pace=tempo_evidence({'recording':audio})['recording']
    f0,voiced,probability=librosa.pyin(audio,fmin=65,fmax=600,sr=16000,frame_length=2048,hop_length=320,fill_na=np.nan)
    valid=np.isfinite(f0)&voiced&(probability>=.5)
    pitch=f0[valid]
    annotation={'pace':pace,'voiced_pitch_fraction':float(valid.mean()),'pitch_estimator':'probabilistic_yin',
                'pitch_annotation_usable':bool(valid.mean()>=.4 and len(pitch)>=20),
                'unverified':['accent','emotional_tone','voice_character','perceived_age','acting_intent'],
                'annotation_source':'measured_audio_not_human_hearing','automatic_submission_qualified':False}
    if len(pitch)>=20:
        q25,q75=np.percentile(pitch,[25,75])
        annotation['pitch_median_hz']=float(np.median(pitch))
        annotation['pitch_iqr_semitones']=float(12*np.log2(q75/q25))
    if not annotation['pitch_annotation_usable']:
        annotation['pitch_limit']='Too few reliable voiced frames; retained estimates cannot rank style compliance'
    return annotation
