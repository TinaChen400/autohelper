"""Assess each saved recording independently, without website A/B positions."""
import hashlib,json,time
import numpy as np
from audio_lab.independent_conversation_assessment import assess,resolve,MODELS
from audio_lab.blind_conflict_review import recording_payload
from audio_lab.local_reasoner import request
from audio_lab.durable_io import write_json


def reconcile_preference(judgments,hashes):
    """A supported delivery preference can break an otherwise good tie.

    Source-detector labels never establish listening quality. Preserve opposing
    interaction evidence, existing preferences and identical-recording guards.
    """
    overall=judgments['overall'];natural=judgments['naturalness']
    side=natural['judgment'];response=judgments['responsiveness']['judgment']
    overall_rows=overall.get('evidence',[])
    adequate_tie=(overall['judgment']=='Unknown' and len(overall_rows)==2
        and all(r.get('score')==2 and r.get('uncertainty') in ('low','medium') for r in overall_rows))
    if (overall['judgment']!='Both Good' and not adequate_tie or side not in ('A','B')
            or hashes.get('A')==hashes.get('B')
            or response not in (side,'Both Good')):return
    rows=natural.get('evidence',[])
    if len(rows)!=2 or resolve(*rows)!=side:return
    judgments['overall']={**overall,'judgment':side,
        'reason':'quality_tie_resolved_by_supported_naturalness',
        'preference_resolution':{'previous':overall['judgment'],'naturalness':side,
            'naturalness_evidence':rows,'responsiveness':response,
            'source_detector_used':False}}


def evaluate(folder,evidence,audio,hashes,passes):
    began=time.monotonic();assessments={};cache={}
    try:
        # Keep model switches bounded: the two Qwen3 criteria precede rhythm.
        for criterion in ('responsiveness','overall','naturalness'):
            if criterion=='naturalness':request('/api/generate',{'model':'qwen3:8b','keep_alive':0,'stream':False})
            write_json(folder/'analysis_progress.json',{'phase':'label_free_'+criterion})
            assessments[criterion]={}
            for name in 'AB':
                packet=recording_payload(evidence,name,(criterion,))
                cache_key=(criterion,json.dumps(packet,sort_keys=True))
                if cache_key not in cache:cache[cache_key]=assess(evidence,name,criterion)
                assessments[criterion][name]=cache[cache_key]
            write_json(folder/'label_free_assessments.json',{'assessments':assessments,
                'website_position_in_model_input':False,'audio_sha256':hashes})
    finally:
        for model in set(MODELS.values()):request('/api/generate',{'model':model,'keep_alive':0,'stream':False})
    judgments={}
    for criterion in ('responsiveness','naturalness','overall'):
        rows=[assessments[criterion][n] for n in 'AB'];choice=resolve(*rows)
        # Independent labels/identical-input caching must never manufacture a
        # directional difference for exactly the same saved recording.
        if hashes['A']==hashes['B'] and choice in ('A','B'):choice='Unknown'
        judgments[criterion]={'judgment':choice,'reason':'label_free_recording_rubrics',
            'evidence':rows,'source':'criterion_specific_independent_recording_models',
            'uncertainty':'uncalibrated_candidate' if choice!='Unknown' else 'high'}
    reconcile_preference(judgments,hashes)
    for n in ('a','b'):judgments['human_'+n]={'judgment':'Unknown','reason':'source_detector_pending','uncertainty':'high'}
    from audio_lab.source_activity import speech_evidence
    noise=np.random.default_rng(42).normal(0,.1,16000*5).astype('float32')
    control=speech_evidence(audio['A'])['speech_fraction']>.3 and speech_evidence(noise)['speech_fraction']<.1
    complete=all(judgments[k]['judgment']!='Unknown' for k in ('responsiveness','naturalness','overall'))
    model_digests={k:assessments[k]['A'].get('model_digest') for k in assessments}
    result={'state':'candidate_ready' if complete else 'uncertain','judgments':judgments,
        'audio_sha256':hashes,'separate_short_long_passes':passes,
        'auditory_control_passed':bool(control),'auditory_control_kind':'speech_activity_not_perceptual_accuracy',
        'order_checks_passed':complete,'position_guard':'website_labels_excluded_from_model_inputs',
        'reasoner_model':'criterion_specific_label_free','reasoner_digest':hashlib.sha256(json.dumps(model_digests,sort_keys=True).encode()).hexdigest(),
        'criterion_models':MODELS,'elapsed_seconds':round(time.monotonic()-began,3),
        'reasoning_profile':'independent_recording_rubrics','best_effort_requested':True,
        'relisten_plan':[],'reference_labels_used':False,'real_ui_operated':False,'submitted':False,
        'validated_for_live_auto_submit':False,
        'limitations':['Independent scores are model candidates, not established human preference ground truth.']}
    write_json(folder/'conversation_review.json',result)
    return result
