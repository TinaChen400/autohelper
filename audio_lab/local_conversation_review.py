"""Composite local audio analysis plus local reasoning, with A/B order checks."""
import hashlib
import json
from pathlib import Path
import time
from audio_lab.conversation_judge import audio_input
from audio_lab.conversation_evidence import note
from audio_lab.local_reasoner import compare,request,MODEL
from audio_lab.durable_io import write_json
from audio_lab.source_activity import speech_evidence
from conversation_listening import initial_replays

def requested_criteria(folder):
    defaults=('responsiveness','naturalness','overall')
    try:
        instructions=json.loads((Path(folder)/'question_instructions.json').read_text(encoding='utf-8'))
        identity=json.loads((Path(folder)/'identity.json').read_text(encoding='utf-8'))
        from audio_lab.direct_delivery_notes import supplementary_profile
        if supplementary_profile(instructions,identity) is not None:
            return tuple(key for key in defaults if key in instructions['required_keys'])
    except (OSError,ValueError,TypeError):pass
    return defaults


def review(folder,*,thinking=False,independent_fallback=False,best_effort=False):
    folder=Path(folder);started=time.monotonic()
    evidence=json.loads((folder/'acoustic_evidence.json').read_text(encoding='utf-8'))
    if evidence.get('state')!='complete' or not {'A','B'}<=set(evidence.get('utmos',{})):
        raise RuntimeError('Local acoustic analysis is incomplete; refusing partial or stale evidence')
    audio={name:audio_input(folder/(name+'.wav')) for name in ('A','B')}
    hashes={name:hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest() for name in audio}
    if any(evidence.get('audio_sha256',{}).get(name)!=digest for name,digest in hashes.items()):
        raise RuntimeError('Audio observations do not match the current question recordings')
    durations={name:len(x)/16000 for name,x in audio.items()}
    evidence['durations']=durations
    actions=initial_replays(durations);passes=[]
    for action in actions:
        x=audio[action.player][round(action.start*16000):round(action.end*16000)]
        passes.append({**action.to_dict(),'analysis':speech_evidence(x),
            'scope':'local_waveform_speech_activity_pass','sha256':hashlib.sha256(x.tobytes()).hexdigest()})
    from audio_lab.paired_delivery_review import eligible
    if eligible(folder):
        # The page's criterion applies in review mode too; it must not fall
        # back to the legacy holistic audio-quality criterion when submit is off.
        from audio_lab.paired_delivery_review import evaluate
        return evaluate(folder,evidence,audio,hashes,passes)
    if best_effort:
        from audio_lab.label_free_conversation_review import evaluate
        return evaluate(folder,evidence,audio,hashes,passes)
    context=evidence.get('conversation_context',{})
    phrase_path=folder/'rationale_phrase_review.json'
    phrase_data=json.loads(phrase_path.read_text(encoding='utf-8')) if phrase_path.exists() else {}
    phrase_observations=(phrase_data.get('observations',[]) if phrase_data.get('audio_sha256')==hashes else [])
    passage_path=folder/'rationale_passage_review.json'
    passage_data=json.loads(passage_path.read_text(encoding='utf-8')) if passage_path.exists() else {}
    passages=passage_data.get('observations',[]) if passage_data.get('audio_sha256')==hashes else []
    from audio_lab.criterion_evidence import payload as criterion_payload
    try:
        first={'judgments':{}};second={'judgments':{}}
        keys=requested_criteria(folder)
        groups=tuple((key,) for key in keys)
        for criteria in groups:
            label='_'.join(criteria)
            write_json(folder/'analysis_progress.json',{'phase':'local_reasoning_'+label+'_AB'})
            a=compare(criterion_payload(evidence,('A','B'),criteria[0],passages),criteria=criteria,keep_alive='5m',thinking=thinking)
            first.update({k:v for k,v in a.items() if k!='judgments'});first['judgments'].update(a['judgments'])
            write_json(folder/'reasoning_AB.json',first)
            write_json(folder/'analysis_progress.json',{'phase':'local_reasoning_'+label+'_BA'})
            b=compare(criterion_payload(evidence,('B','A'),criteria[0],passages),criteria=criteria,keep_alive='5m',thinking=thinking)
            second.update({k:v for k,v in b.items() if k!='judgments'});second['judgments'].update(b['judgments'])
            write_json(folder/'reasoning_BA.json',second)
    finally:
        if not best_effort:
            request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False})
    judgments={key:{'judgment':'Unknown','reason':'not_requested_by_verified_question','uncertainty':'high'}
               for key in ('responsiveness','naturalness','overall') if key not in keys}
    for key in keys:
        a=first['judgments'][key];b=second['judgments'][key]
        reverse={'A':'B','B':'A'}.get(b['judgment'],b['judgment'])
        consistent=a['judgment']==reverse and a['judgment']!='Unknown' and a['uncertainty']!='high' and b['uncertainty']!='high'
        if hashes['A']==hashes['B'] and a['judgment'] in ('A','B'):consistent=False
        judgments[key]={'judgment':a['judgment'] if consistent else 'Unknown',
            'reason':'consistent_local_evidence_review' if consistent else 'order_conflict_or_insufficient_evidence',
            'evidence':[a['reason'],b['reason']],'source':'local_audio_models_plus_local_reasoning',
            'uncertainty':'high' if not consistent else 'controlled_evidence_not_population_accuracy'}
    for name in ('a','b'):judgments['human_'+name]={'judgment':'Unknown','reason':'source_detector_pending','uncertainty':'high'}
    pending=[key for key in keys if judgments[key]['judgment']=='Unknown']
    rechecks=[]
    order_checks_passed=not pending
    if best_effort:
        # At most two batched calls, only for unresolved dimensions. Neither
        # input contains a website side, previous vote, or competing recording.
        try:
            if pending:
                from audio_lab.blind_conflict_review import adjudicate
                separated={key:adjudicate(evidence,(key,),allow_specialist=False) for key in pending}
                refined={'judgments':{key:row['judgments'][key] for key,row in separated.items()},
                         'criterion_reviews':separated,'criterion_isolated':True}
                write_json(folder/'blind_conflict_review.json',refined)
                judgments.update(refined['judgments'])
                rechecks=list(pending)
        finally:
            request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False})
    if pending and not best_effort:
        from audio_lab.grounded_refinement import refine
        write_json(folder/'review_replay_requests.json',{'players':['A','B'],'dimensions':pending,'reason':'uncertain_judgment_review'})
        write_json(folder/'analysis_progress.json',{'phase':'grounded_recheck','dimensions':pending})
        agreed={key:judgments[key]['judgment'] for key in keys if key not in pending}
        from functools import partial
        refined=refine(evidence,('A','B'),pending,agreed,context,call=partial(compare,thinking=thinking))
        write_json(folder/'grounded_recheck.json',refined)
        judgments.update(refined['judgments']);rechecks=pending
    if independent_fallback and not best_effort:
        from audio_lab.independent_conversation_assessment import assess,resolve
        unresolved=[key for key in keys if judgments[key]['judgment']=='Unknown']
        separate={}
        try:
            for key in unresolved:
                write_json(folder/'analysis_progress.json',{'phase':'independent_recording_assessment','dimension':key})
                rows={name:assess(evidence,name,key) for name in ('A','B')}
                for local_model in {item['model'] for item in rows.values()}:
                    request('/api/generate',{'model':local_model,'keep_alive':0,'stream':False})
                choice=resolve(rows['A'],rows['B']);separate[key]={'assessments':rows,'judgment':choice}
                if choice!='Unknown':
                    judgments[key]={'judgment':choice,'reason':'separate_recording_rubric_assessment',
                        'evidence':[rows[name]['reason'] for name in ('A','B')],
                        'source':'local_single_recording_evidence_assessment',
                        'uncertainty':'candidate_not_human_calibrated'}
                write_json(folder/'independent_assessment.json',separate)
        finally:
            if unresolved:request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False})
    noise=__import__('numpy').random.default_rng(42).normal(0,.1,16000*5).astype('float32')
    activity_control=speech_evidence(audio['A'])['speech_fraction']>.3 and speech_evidence(noise)['speech_fraction']<.1
    result={'state':'candidate_ready' if all(judgments[key]['judgment']!='Unknown' for key in keys) else 'uncertain',
        'required_quality_keys':list(keys),
        'judgments':judgments,'audio_sha256':hashes,'separate_short_long_passes':passes,
        'auditory_control_passed':bool(activity_control),'auditory_control_kind':'local_speech_activity_vs_noise_not_semantic_accuracy',
        'order_checks_passed':order_checks_passed,
        'reasoner_model':first['model'],'reasoner_digest':first['model_digest'],
        'elapsed_seconds':time.monotonic()-started,'source_kind':'local_composite_model_candidates',
        'relisten_plan':[{'dimension':key,'reason':'position_blind_conflict_review' if best_effort else 'additional_grounded_recheck','players':['A','B']} for key in rechecks],
        'reference_labels_used':False,'real_ui_operated':False,'submitted':False,
        'reasoning_profile':'criterion_isolated_two_order',
        'best_effort_requested':best_effort,
        'validated_for_live_auto_submit':False,'limitations':['受控失真对照通过不等于真实人类偏好准确率。','文本推理模型通过本机音频模型的证据评判，不声称直接听到录音。']}
    write_json(folder/'conversation_review.json',result)
    return result
