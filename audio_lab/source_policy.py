"""Calibrate source candidates on development controls, never original A/B."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np


def candidate(sample,parameters):
    rows=sorted((row for row in sample['windows'] if row.get('energy_active_fraction',0)>=parameters['active_min']),
                key=lambda row:row['start'])
    positive=[row for row in rows if row['fake_score']>=parameters['fake_threshold']]
    pairs=[(a,b) for a,b in zip(positive,positive[1:]) if a['start']<b['start']<=a['end']
           and b['end']-a['start']>=parameters['cluster_seconds']]
    if pairs:
        a,b=max(pairs,key=lambda pair:min(pair[0]['fake_score'],pair[1]['fake_score']))
        return {'judgment':'AI','reason':'sustained_local_synthesis_candidate',
                'bounds_seconds':[a['start'],b['end']],'supporting_windows':[a,b]}
    intervals=[]
    for row in rows:
        if intervals and row['start']<=intervals[-1][1]:intervals[-1][1]=max(intervals[-1][1],row['end'])
        else:intervals.append([row['start'],row['end']])
    duration=max((row['end'] for row in sample['windows']),default=0.)
    coverage=sum(b-a for a,b in intervals)/max(duration,.001)
    if len(rows)>=2 and coverage>=parameters['human_coverage_min'] and float(np.quantile([row['fake_score'] for row in rows],.8))<=parameters['human_ceiling']:
        return {'judgment':'human','reason':'predominantly_low_source_scores','active_coverage':coverage}
    return {'judgment':'Unknown','reason':'insufficient_or_conflicting_source_evidence','active_coverage':coverage}


def metrics(cases,parameters):
    predictions={key:candidate(value['sample'],parameters)['judgment'] for key,value in cases.items()}
    errors=[key for key,prediction in predictions.items() if prediction!='Unknown' and prediction!=cases[key]['label']]
    unknown=[key for key,prediction in predictions.items() if prediction=='Unknown']
    totals={label:sum(c['label']==label for c in cases.values()) for label in ('AI','human')}
    correct={label:sum(cases[key]['label']==label and prediction==label for key,prediction in predictions.items()) for label in totals}
    return {'predictions':predictions,'wrong_count':len(errors),'wrong_ids':errors,'unknown_count':len(unknown),
            'unknown_ids':unknown,'total':len(cases),'totals_by_label':totals,'correct_by_label':correct,
            'false_AI_count':sum(cases[key]['label']=='human' for key in errors)}


def calibrate(development):
    trials=[]
    for fake,ceiling in itertools.product((.5,.7,.8,.9,.95,.99),(.05,.1,.2)):
        parameters={'fake_threshold':fake,'human_ceiling':ceiling,'active_min':.5,
                    'cluster_seconds':6.,'human_coverage_min':.5}
        result=metrics(development,parameters)
        # Wrong declarations cost more than abstaining; ties favor conservative
        # positive thresholds and lower human ceilings. No test labels enter here.
        rank=(result['wrong_count'],result['unknown_count'],result['false_AI_count'],-fake,ceiling)
        trials.append((rank,parameters,result))
    _,parameters,result=min(trials,key=lambda row:row[0])
    return parameters,result


def screening_passed(result):
    return (result['wrong_count']==0 and result['unknown_count']/max(1,result['total'])<=.2
            and all(result['totals_by_label'][label]>=5 and result['correct_by_label'][label]/result['totals_by_label'][label]>=.8
                    for label in ('AI','human')))


def apply_profile(report,profile):
    model=report.get('models',{}).get('pella',{})
    errors=[]
    if not profile.get('heldout_screening_passed'):errors.append('heldout_screening_not_passed')
    if model.get('source')!=profile.get('source'):errors.append('model_revision_mismatch')
    if report.get('implementation_sha256')!=profile.get('implementation_sha256'):errors.append('preprocessing_implementation_mismatch')
    methods=set(model.get('normalization',{}).values())
    if methods!=set(profile.get('normalization_methods',[])):errors.append('normalization_mismatch')
    if errors:return {'state':'unqualified','reasons':errors,'candidates':{}}
    return {'state':'screened_candidates_only','production_validated':False,
            'candidates':{key:candidate(value,profile['parameters']) for key,value in model['inputs'].items()}}


def build_profile(manifest,development_report,heldout_report):
    cases={}
    for split,report in (('development',development_report),('heldout',heldout_report)):
        cases[split]={Path(row['path']).stem:{'label':row['label'],
            'sample':report['models']['pella']['inputs'][Path(row['path']).stem]}
            for row in manifest['clips'] if row['split']==split}
        for row in manifest['clips']:
            if row['split']==split and report['inputs'][Path(row['path']).stem].get('sha256')!=row['sha256']:
                raise ValueError('Control input hash mismatch')
    development_speakers={row['speaker_group'] for row in manifest['clips'] if row['split']=='development'}
    heldout_speakers={row['speaker_group'] for row in manifest['clips'] if row['split']=='heldout'}
    if development_speakers&heldout_speakers:raise ValueError('Human speaker leakage across splits')
    dev_voices={row['piper_voice'] for row in manifest['clips'] if row['split']=='development' and row['label']=='AI'}
    test_voices={row['piper_voice'] for row in manifest['clips'] if row['split']=='heldout' and row['label']=='AI'}
    if dev_voices&test_voices:raise ValueError('Synthetic voice leakage across splits')
    parameters,development=calibrate(cases['development'])
    heldout=metrics(cases['heldout'],parameters)
    return {'schema_version':1,'parameters':parameters,'development_metrics':development,'heldout_metrics':heldout,
        'heldout_screening_passed':screening_passed(heldout),'production_validated':False,
        'source':development_report['models']['pella']['source'],
        'implementation_sha256':development_report['implementation_sha256'],
        'normalization_methods':sorted(set(development_report['models']['pella']['normalization'].values())),
        'original_AB_used_for_calibration':False,'limitations':['只有一个合成引擎。','真人为朗读语音，不能代表自由双人对话。','训练数据重合未知；此筛查不是独立生产准确率验证。']}
