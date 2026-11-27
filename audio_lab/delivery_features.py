"""Timing, energy and estimated pitch cues; never emotion or authenticity labels."""
import numpy as np


def measure(audio,turns,activity):
    import librosa
    rows=[];previous_end=None
    for turn in turns:
        start,end=turn['start'],turn['end'];x=audio[round(start*16000):round(end*16000)]
        regions=[(max(start,r['start']),min(end,r['end'])) for r in activity['regions'] if min(end,r['end'])>max(start,r['start'])]
        row={**turn,'speech_fraction':sum(b-a for a,b in regions)/max(.001,end-start)}
        if regions:
            row['gap_after_previous_speaker_seconds']=None if previous_end is None else max(0.,regions[0][0]-previous_end)
            previous_end=regions[-1][1]
        else:row['gap_after_previous_speaker_seconds']=None
        if len(x)>=1024:
            f0,voiced,voicing_probability=librosa.pyin(x,fmin=65,fmax=450,sr=16000,
                frame_length=2048,hop_length=160,fill_na=np.nan)
            flat=librosa.feature.spectral_flatness(y=x,n_fft=512,hop_length=160).reshape(-1)
            times=start+np.arange(len(f0))*.01
            mask=np.zeros(len(f0),bool)
            for a,b in regions:mask|=(times>=a)&(times<=b)
            mask&=flat[:len(f0)]<.2
            mask&=np.isfinite(f0)&(f0>0)
            mask&=voiced
            pitches=f0[mask]
            row['pitch_frame_fraction']=float(mask.mean())
            row['pitch_estimator']='probabilistic_yin_2048_10ms'
            row['pitch_voicing_probability_median']=float(np.median(voicing_probability[mask])) if mask.any() else None
            if len(pitches)>=10:
                q1,q3=np.percentile(pitches,[25,75]);quarter=max(1,len(pitches)//4)
                row.update(estimated_pitch_median_hz=float(np.median(pitches)),
                    estimated_pitch_iqr_semitones=float(12*np.log2(q3/q1)),
                    estimated_pitch_end_minus_start_semitones=float(12*np.log2(np.median(pitches[-quarter:])/np.median(pitches[:quarter]))))
                # Keep local contours rather than reducing an entire turn to
                # one median. Normalize within each turn, not across voices.
                reference=float(np.median(pitches))
                contour=[]
                for offset in range(0,len(f0),5):
                    voiced=f0[offset:offset+5][mask[offset:offset+5]]
                    contour.append(float(12*np.log2(np.median(voiced)/reference)) if len(voiced)>=3 else None)
                steps=[abs(b-a) for a,b in zip(contour,contour[1:])
                       if a is not None and b is not None and abs(b-a)<6]
                local_ranges=[]
                for offset in range(0,len(contour)-7,4):
                    values=[v for v in contour[offset:offset+8] if v is not None]
                    if len(values)>=6:local_ranges.append(float(np.percentile(values,90)-np.percentile(values,10)))
                row['prosody']={'pitch_movement_semitones_per_50ms':float(np.median(steps)) if steps else None,
                    'flat_local_window_fraction':float(np.mean(np.asarray(local_ranges)<.6)) if local_ranges else None,
                    'pitch_contour_semitones':[round(v,2) if v is not None else None for v in contour[::4]],
                    'pitch_contour_step_seconds':.2,
                    'limit':'Estimated pitch only; octave jumps excluded from movement. More variation is not automatically better.'}
            speech=np.concatenate([audio[round(a*16000):round(b*16000)] for a,b in regions]) if regions else x
            row['speech_rms_dbfs']=float(20*np.log10(max(1e-9,float(np.sqrt(np.mean(speech**2))))))
            width=800
            if len(speech)>=width*12:
                frames=speech[:len(speech)//width*width].reshape(-1,width)
                levels=20*np.log10(np.maximum(np.sqrt(np.mean(frames**2,axis=1)),1e-6))
                row.setdefault('prosody',{})['voiced_energy_range_db']=float(np.percentile(levels,90)-np.percentile(levels,25))
            gaps=[b-a for (_,a),(b,_) in zip(regions,regions[1:]) if b>a]
            row['within_turn_pauses']={'count':len(gaps),'total_seconds':float(sum(gaps)),
                'longest_seconds':float(max(gaps,default=0)),
                'scope':'within_estimated_turn_not_verified_sentence_or_response_boundaries'}
        rows.append(row)
    return {'turns':rows,'scope':'estimated_acoustic_delivery_not_emotion_labels',
        'limits':'Pitch estimates can be wrong. Different speakers have different pitch/energy baselines. Zero measured gap does not distinguish overlap from an immediate response.'}
