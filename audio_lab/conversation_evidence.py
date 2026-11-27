"""Measured supporting evidence, remapped with the actual audio order."""
import json


def note(report,names):
    evidence={}
    for label,name in zip(('A','B'),names):
        row=report.get('acoustic_observations',{}).get(name)
        if not row:continue
        speech=row['speech_activity']
        regions=speech['regions']
        duration=report.get('durations',{}).get(name)
        if duration is None:
            # Older diagnostics do not store duration; callers provide it.
            continue
        evidence[label]={'duration_seconds':duration,'speech_fraction':speech['speech_fraction'],
            'internal_speech_gaps_per_minute':row['internal_gap_count']*60/duration,
            'internal_speech_gap_fraction':row['internal_gap_total_seconds']/duration,
            'longest_internal_speech_gap_seconds':row['max_internal_gap_seconds'],
            'near_peak_sample_fraction':row['near_peak_fraction'],
            'acoustic_mos_utmos':report.get('utmos',{}).get(name,{}).get('score'),
            'signal_mos_sigmos':report.get('quality',{}).get(name,{}).get('MOS_SIG'),
            'noise_mos_sigmos':report.get('quality',{}).get(name,{}).get('MOS_NOISE'),
            'overall_mos_sigmos':report.get('quality',{}).get(name,{}).get('MOS_OVRL')}
    if not evidence:return ''
    return ('\nIndependent measurements for the attached recordings: '+json.dumps(evidence)+
        '\nThese are measurements, not claims of direct listening. A text-only evaluator must not invent heard details. '
        'Gaps are speech/non-speech intervals, NOT speaker-turn labels. '
        'A high near-peak fraction can support clipping only with audible or other acoustic evidence. '
        'MOS measures signal quality, not human origin or conversational responsiveness. '
        'Consider whether repeated interruptions or distortion make either recording worse on THIS criterion. '
        'Do not assume the first recording is better; compare the evidence for both.')
