"""One bounded recheck with exact numeric relations, not repeated-answer voting."""
from audio_lab.conversation_evidence import note
from audio_lab.local_reasoner import compare,request,MODEL


def relations(evidence,names):
    a,b=names;rows=[]
    values={}
    for name in names:
        obs=evidence['acoustic_observations'][name];duration=evidence['durations'][name]
        values[name]={'speech_fraction':obs['speech_activity']['speech_fraction'],
            'internal_gap_fraction':obs['internal_gap_total_seconds']/duration,
            'internal_gaps_per_minute':obs['internal_gap_count']*60/duration,
            'max_internal_gap_seconds':obs['max_internal_gap_seconds'],
            'near_peak_fraction':obs['near_peak_fraction'],
            'acoustic_mos_utmos':evidence['utmos'][name]['score'],
            'signal_mos_sigmos':evidence['quality'][name]['MOS_SIG']}
    for key in values[a]:
        x,y=values[a][key],values[b][key]
        rows.append({'measurement':key,'A':x,'B':y,'numeric_relation':'A > B' if x>y else 'A < B' if x<y else 'A = B'})
    for key in ('MOS_NOISE','MOS_OVRL'):
        x=evidence.get('quality',{}).get(a,{}).get(key);y=evidence.get('quality',{}).get(b,{}).get(key)
        if isinstance(x,(int,float)) and isinstance(y,(int,float)):
            rows.append({'measurement':key,'A':x,'B':y,'numeric_relation':'A > B' if x>y else 'A < B' if x<y else 'A = B'})
    return rows


def refine(evidence,names,criteria,agreed,context=None,call=compare):
    outputs=[]
    try:
        for reverse in (False,True):
            order=tuple(reversed(names)) if reverse else tuple(names)
            priors={key:({'A':'B','B':'A'}.get(value,value) if reverse else value) for key,value in agreed.items()}
            payload={'measured_audio_evidence':note(evidence,order),'machine_checked_numeric_relations':relations(evidence,order),
                'previously_agreed_dimensions':priors,
                'conversation_context':{label:(context or {}).get(name,{}) for label,name in zip(('A','B'),order)},
                'review_instruction':'Recheck the requested unresolved criteria. The numeric relations are computed, not model guesses. '
                    'For overall preference consider the already agreed interaction/naturalness alongside signal fidelity; do not mechanically copy them. '
                    'No reference answer is supplied. Retain Unknown if the tradeoff cannot be supported. Do not invent audible evidence.'}
            outputs.append(call(payload,criteria=tuple(criteria),keep_alive='5m'))
    finally:request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False})
    judgments={}
    for key in criteria:
        a,b=outputs[0]['judgments'][key],outputs[1]['judgments'][key]
        mapped={'A':'B','B':'A'}.get(b['judgment'],b['judgment'])
        known=a['judgment']==mapped and a['judgment']!='Unknown' and a['uncertainty']!='high' and b['uncertainty']!='high'
        judgments[key]={'judgment':a['judgment'] if known else 'Unknown',
            'reason':'resolved_by_additional_grounding' if known else 'recheck_still_uncertain',
            'evidence':[a['reason'],b['reason']],'source':'local_audio_models_plus_local_reasoning',
            'uncertainty':'controlled_evidence_not_population_accuracy' if known else 'high'}
    return {'judgments':judgments,'orders':outputs,'new_information':'exact_numeric_relations_and_prior_agreed_dimensions',
        'independent_model_votes':False,'bounded_recheck_count':1}
