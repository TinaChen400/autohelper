"""User-authorized low-confidence completion, retaining original model results."""
from copy import deepcopy
import math


def complete_candidates(result,folder):
    revised=deepcopy(result)
    decisions={}
    judgments=revised.get('judgments',{})
    for name in ('A','B'):
        key='human_'+name.lower()
        if judgments.get(key,{}).get('judgment') in ('真人','AI'):continue
        sample=result.get('source_evidence',{}).get('models',{}).get('pella',{}).get('inputs',{}).get(name,{})
        expected=result.get('audio_sha256',{}).get(name)
        observed=result.get('source_evidence',{}).get('inputs',{}).get(name,{}).get('sha256')
        if expected and expected!=observed:continue
        score=sample.get('median_fake_score')
        if not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:continue
        speech=result.get('source_candidates',{}).get(name,{}).get('speech_evidence',{})
        if speech and speech.get('speech_fraction',0)<.2:continue
        choice='AI' if score>=.5 else '真人'
        judgments[key]={**judgments.get(key,{}),'judgment':choice,'uncertainty':'low_confidence_estimate',
            'source':'user_authorized_native_source_tendency','reason':'用户允许不确定时按现有证据给出最可能判断。',
            'original_judgment':result.get('judgments',{}).get(key,{}).get('judgment'),
            'median_model_score':score,'score_is_authenticity_probability':False}
        decisions[key]=deepcopy(judgments[key])
    # Conflicting preference judgments must be resolved in the audio review.
    # Taking AB after AB/BA disagree reinstates the very position bias that
    # the order check detected. Missing evidence remains explicitly Unknown.
    if decisions:
        revised['best_effort_completion']={'user_authorized':True,'decisions':decisions,
            'original_report':'conversation_review.json','confidence':'low','production_validated':False}
        if (all(judgments.get(k,{}).get('judgment') in ('A','B','Both Good','Both Bad')
                for k in ('responsiveness','naturalness','overall')) and
                all(judgments.get(k,{}).get('judgment') in ('真人','AI') for k in ('human_a','human_b'))):
            revised['state']='candidate_ready'
        revised['validated_for_live_auto_submit']=False
    return revised,decisions
