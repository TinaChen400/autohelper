"""Broad section cues from measured contours, no invented emotion or quotes."""
import numpy as np


def cues(evidence):
    context=evidence.get('conversation_context',{});durations=evidence.get('durations',{})
    result=[]
    for section in range(3):
        measurements={};bounds={}
        for name in 'AB':
            total=durations.get(name,0)
            if total<=0:break
            turns=[t for t in context.get(name,{}).get('delivery_measurements',{}).get('turns',[])
                if int(min(2,((t['start']+t['end'])/2)/total*3))==section
                and t.get('prosody',{}).get('flat_local_window_fraction') is not None
                and t.get('pitch_frame_fraction',0)>=.4 and t['end']-t['start']>=2]
            if not turns:break
            measurements[name]={'flat_fraction':float(np.median([t['prosody']['flat_local_window_fraction'] for t in turns])),
                'range_semitones':float(np.median([t.get('estimated_pitch_iqr_semitones',0) for t in turns]))}
            bounds[name]={'start':min(t['start'] for t in turns),'end':max(t['end'] for t in turns)}
        if set(measurements)!=set('AB'):continue
        varied=min(measurements,key=lambda n:measurements[n]['flat_fraction']);flat='B' if varied=='A' else 'A'
        difference=measurements[flat]['flat_fraction']-measurements[varied]['flat_fraction']
        if difference<.2 or measurements[varied]['range_semitones']-measurements[flat]['range_semitones']<2:continue
        location=('in the opening section','in the middle section','near the end')[section]
        result.append({'id':'prosody_'+str(section),'kind':'section_pitch_contour','phrase':'measured section',
            'location':location,'location_only':True,'bounds':bounds,
            'facts':{varied:'has more rise and fall in this section',flat:'keeps the pitch more level here'},
            'measurements':measurements,'strength':difference+1,
            'checks':['immutable_PCM_hashes','within_turn_local_pitch_contours','matching_broad_section'],
            'limit':'Pitch estimates only; no verified emotion or word stress. More variation is not automatically better.'})
    return result
