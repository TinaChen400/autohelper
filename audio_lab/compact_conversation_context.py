"""Lossless transcript plus rounded delivery evidence, without duplicate turns."""
import math


def compact_context(context):
    def clean(value):
        if isinstance(value,float):return round(value,3) if math.isfinite(value) else None
        if isinstance(value,list):return [clean(item) for item in value]
        if isinstance(value,dict):return {key:clean(item) for key,item in value.items()}
        return value
    output={}
    for name,row in context.items():
        transcription=row.get('transcription',{})
        delivery=row.get('delivery_measurements',{})
        estimates=row.get('estimated_turns',{})
        gaps=[turn['gap_after_previous_speaker_seconds'] for turn in delivery.get('turns',[])
            if isinstance(turn.get('gap_after_previous_speaker_seconds'),(int,float))]
        gaps.sort()
        output[name]=clean({
            'asr_text_unverified':transcription.get('text',''),
            'delivery_turns':delivery.get('turns',[]),
            'estimated_response_gap_summary':({'count':len(gaps),'median_seconds':gaps[len(gaps)//2],
                'maximum_seconds':max(gaps),'count_over_two_seconds':sum(gap>2 for gap in gaps)} if gaps else None),
            'speaker_clustering':{key:estimates.get(key) for key in
                ('cluster_cosine_distance','silhouette','scope','speaker_identities_verified')},
            'limits':delivery.get('limits',[]),
            'affect_limits':row.get('affect_limits','No verified emotion labels supplied.'),
            'instruction':'ASR and speaker labels are estimates. Do not infer delivery quality from transcript spelling. '
                'Use turn-level timing, pitch and energy together; more variation or shorter pauses is not automatically better.'})
    return output
