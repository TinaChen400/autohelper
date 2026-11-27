"""Prevent recording-fidelity ranks from deciding interaction/rhythm criteria."""
from audio_lab.compact_conversation_context import compact_context
from audio_lab.conversation_evidence import note


def payload(evidence,order,criterion,passages=()):
    labels={name:label for label,name in zip(('A','B'),order)}
    context=compact_context(evidence.get('conversation_context',{}))
    data={'criterion':criterion,'conversation_context':{labels[n]:context.get(n,{}) for n in order},
          'limits':'ASR and turn boundaries are estimates. Missing observations remain unknown; do not invent heard details.'}
    if criterion=='naturalness':
        data['rhythm_observations']={}
        for name in order:
            row=evidence.get('acoustic_observations',{}).get(name,{})
            duration=evidence.get('durations',{}).get(name)
            if duration:
                data['rhythm_observations'][labels[name]]={
                    'speech_fraction':row.get('speech_activity',{}).get('speech_fraction'),
                    'internal_pause_fraction':row.get('internal_gap_total_seconds',0)/duration,
                    'longest_internal_pause_seconds':row.get('max_internal_gap_seconds'),
                    'internal_pauses_per_minute':row.get('internal_gap_count',0)*60/duration}
        data['limits']+=' Missing turn clustering does not erase measured phrase rhythm. Ordinary short pauses are not defects; repeated large breaks can be.'
    if criterion=='overall':
        from audio_lab.grounded_refinement import relations
        data.update(measured_audio_evidence=note(evidence,order),machine_checked_numeric_relations=relations(evidence,order))
        data['limits']+=' Noise and overall fidelity matter as well as speech clarity. Do not ignore a large measured noise degradation because signal MOS is similar. MOS values use a 1-poor to 5-excellent scale.'
    if criterion!='responsiveness':
        data['localized_passage_comparisons']=[{'phrase':o['phrase'],
            'facts':{labels[n]:v for n,v in o['facts'].items()},'limit':o['limit']} for o in passages[:4]]
    else:
        # Within-phrase silence/pace is not evidence of a reaction to someone.
        data['limits']+=' Evaluate reciprocal transitions only. No signal MOS, within-phrase gaps or fidelity ranks are supplied.'
        data['response_timing_in_seconds']={labels[n]:context.get(n,{}).get('estimated_response_gap_summary') for n in order}
        data['limits']+=' Repeated gaps over TWO SECONDS are multi-second delays, not short immediate replies. Do not call a multi-second median short. If transition evidence is missing, use Unknown.'
    return data
