"""Position-checked relative prosody review, never independent integer scores."""
import json,time,re
import numpy as np
from audio_lab.compact_conversation_context import compact_context
from audio_lab.local_reasoner import compare,request,MODEL
from audio_lab.durable_io import write_json


def eligible(folder):
    try:
        rows=json.loads((folder/'rationale_transcript_observation.json').read_text(encoding='utf-8'))['lines']
        from conversation_task_profile import delivery_profile
        profile=delivery_profile(rows)
        return profile is not None and profile['scope']=='spoken_delivery'
    except (OSError,ValueError,KeyError,TypeError):return False


def packet(evidence,order):
    context=compact_context(evidence.get('conversation_context',{}))
    clips={}
    for label,name in zip('AB',order):
        row=dict(context.get(name,{}))
        turns=[dict(t) for t in row.get('delivery_turns',[])]
        first=turns[0].get('speaker') if turns else None
        for t in turns:
            t['estimated_role']='first_voice' if t.get('speaker')==first else 'second_voice'
            p=dict(t.get('prosody',{}))
            if 'pitch_contour_semitones' in p:
                contour=p['pitch_contour_semitones'];step=max(1,len(contour)//16)
                p['pitch_contour_semitones']=contour[::step]
                p['pitch_contour_step_seconds']=p.get('pitch_contour_step_seconds',.2)*step
            t['prosody']=p
        row['delivery_turns']=turns
        row['role_summaries']={}
        for role in ('first_voice','second_voice'):
            selected=[t for t in turns if t['estimated_role']==role]
            summary={}
            for feature in ('estimated_pitch_iqr_semitones','estimated_pitch_end_minus_start_semitones'):
                values=[t[feature] for t in selected if isinstance(t.get(feature),(int,float))]
                if values:summary[feature]=round(float(np.median(values)),3)
            for feature in ('pitch_movement_semitones_per_50ms','flat_local_window_fraction','voiced_energy_range_db'):
                values=[t.get('prosody',{}).get(feature) for t in selected]
                values=[v for v in values if isinstance(v,(int,float))]
                if values:summary[feature]=round(float(np.median(values)),3)
            seconds=sum(max(0,t.get('end',0)-t.get('start',0)) for t in selected)
            if seconds:
                summary['within_turn_pause_fraction']=round(sum(t.get('within_turn_pauses',{}).get('total_seconds',0) for t in selected)/seconds,3)
            row['role_summaries'][role]=summary
        clips[label]={**row,'duration':evidence.get('durations',{}).get(name)}
    return {'scope':'delivery_only_no_source_or_signal_quality','recordings':clips,
        'machine_checked_contrasts':contrasts(clips),
        'comparison':'Compare the same conversational content across both recordings. '
        'Use local contour shapes, pitch movement, energy emphasis cues and within-turn pause distribution together. '
        'Do not reward exaggerated modulation, faster speech or fewer pauses automatically. '
        'Relate acoustic expression to conversational questions and replies; emotion is unverified.',
        'limits':'ASR and speaker boundaries are estimates; no verified lexical stress or emotion labels.'}


def contrasts(clips):
    """Descriptive differences only, never turn larger into a preference."""
    result=[]
    for role in ('first_voice','second_voice'):
        a=clips['A'].get('role_summaries',{}).get(role,{})
        b=clips['B'].get('role_summaries',{}).get(role,{})
        for key,minimum in (('estimated_pitch_iqr_semitones',1.5),
                            ('pitch_movement_semitones_per_50ms',.15),
                            ('flat_local_window_fraction',.15),('voiced_energy_range_db',3),
                            ('within_turn_pause_fraction',.04)):
            if key not in a or key not in b or abs(a[key]-b[key])<minimum:continue
            high='A' if a[key]>b[key] else 'B'
            result.append({'role':role,'feature':key,'A':a[key],'B':b[key],
                'higher':high,'lower':'B' if high=='A' else 'A',
                'limit':'Different does not automatically mean better; assess phrasing and context.'})
    return result


def reconcile(first,second,hashes):
    judgments={}
    for key in ('responsiveness','naturalness','overall'):
        a=first['judgments'][key];b=second['judgments'][key]
        back={'A':'B','B':'A'}.get(b['judgment'],b['judgment'])
        agreed=a['judgment']==back and a['judgment']!='Unknown' and all(x['uncertainty']!='high' for x in (a,b))
        if hashes['A']==hashes['B'] and a['judgment'] in ('A','B'):agreed=False
        judgments[key]={'judgment':a['judgment'] if agreed else 'Unknown',
            'reason':'paired_prosody_context_both_orders' if agreed else 'paired_order_conflict_or_insufficient_evidence',
            'evidence':[a['reason'],b['reason']],'uncertainty':'uncalibrated_candidate' if agreed else 'high',
            'source':'paired_local_prosody_context'}
    return judgments


def evaluate(folder,evidence,audio,hashes,passes,model='qwen2.5:14b'):
    began=time.monotonic()
    from conversation_task_profile import delivery_profile
    observed=json.loads((folder/'rationale_transcript_observation.json').read_text(encoding='utf-8'))
    profile=delivery_profile(observed['lines'])
    if profile is None:raise RuntimeError('This page does not match the conversation Elo delivery variant')
    write_json(folder/'task_profile.json',profile)
    try:
        write_json(folder/'analysis_progress.json',{'phase':'paired_delivery_AB'})
        first=compare(packet(evidence,('A','B')),model=model,thinking=False,delivery_only=True,keep_alive='5m')
        write_json(folder/'paired_delivery_AB.json',first)
        write_json(folder/'analysis_progress.json',{'phase':'paired_delivery_BA'})
        second=compare(packet(evidence,('B','A')),model=model,thinking=False,delivery_only=True,keep_alive=0)
        write_json(folder/'paired_delivery_BA.json',second)
    finally:request('/api/generate',{'model':model,'keep_alive':0,'stream':False})
    judgments=reconcile(first,second,hashes)
    activity=all(evidence.get('acoustic_observations',{}).get(n,{}).get('speech_activity',{}).get('speech_fraction',0)>.3 for n in 'AB')
    for n in 'ab':judgments['human_'+n]={'judgment':'Unknown','reason':'source_detector_pending','uncertainty':'high'}
    result={'state':'candidate_ready' if all(judgments[k]['judgment']!='Unknown' for k in ('responsiveness','naturalness','overall')) else 'uncertain',
        'judgments':judgments,'audio_sha256':hashes,'separate_short_long_passes':passes,
        'auditory_control_passed':activity,'auditory_control_kind':'waveform_activity_only_not_perceptual_accuracy',
        'order_checks_passed':all(judgments[k]['judgment']!='Unknown' for k in ('responsiveness','naturalness','overall')),
        'reasoner_model':first['model'],'reasoner_digest':first['model_digest'],
        'elapsed_seconds':time.monotonic()-began,'reasoning_profile':'paired_prosody_context_two_order',
        'direct_audio_listening':False,'emotion_labels_verified':False,'validated_for_live_auto_submit':False,
        'limitations':['Local acoustic-context inference; real preference accuracy remains uncalibrated.']}
    write_json(folder/'conversation_review.json',result)
    return result
