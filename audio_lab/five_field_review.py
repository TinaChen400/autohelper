"""Complete current five-field forms from bound audio notes and source evidence."""
import copy,hashlib,json
from pathlib import Path
from audio_lab.durable_io import write_json
from audio_lab.overall_delivery_review import current_sources,evaluate,fingerprint

PROTOCOL='five_field_audio_evidence_v1'
KEYS=('responsiveness','naturalness','overall','human_a','human_b')
REVIEW_KEYS=KEYS+('pronunciation','speaker')
QUALITY_KEYS=('responsiveness','naturalness','overall','pronunciation')


def finalize(folder,result,*,call=None,source_report=None):
    folder=Path(folder)
    identity,hashes,notes,notes_sha=current_sources(folder,result)
    required=result.get('task_profile',{}).get('required_answers',[])
    from conversation_schema import supported
    if not supported(required):raise ValueError('Review requires a verified inventory of known criteria')
    active=tuple(k for k in REVIEW_KEYS if k in required)
    quality=tuple(k for k in QUALITY_KEYS if k in active)
    reference_choice=None;reference_digest=None
    if 'speaker' in active:
        from audio_lab.reference_conversation_evidence import bound_choice
        write_json(folder/'analysis_progress.json',{'phase':'reference_speaker_comparison'})
        reference_choice,reference_digest=bound_choice(folder,refresh=True)
    needs_source=any(k.startswith('human_') for k in active)
    if not needs_source:
        source_report={'device':'not_required','inputs':{n:{'sha256':hashes[n]} for n in 'AB'}}
    if source_report is None:
        path=folder/'source_detector_comparison.json'
        try:source_report=json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError):source_report={}
        if any(source_report.get('inputs',{}).get(n,{}).get('sha256')!=hashes[n]
               or not source_report.get('models',{}).get('pella',{}).get('inputs',{}).get(n,{}).get('windows') for n in 'AB'):
            from audio_lab.source_detector_compare import score
            write_json(folder/'analysis_progress.json',{'phase':'five_field_source_analysis'})
            source_report=score(folder,model_names=('pella',))
    if any(source_report.get('inputs',{}).get(n,{}).get('sha256')!=hashes[n] for n in 'AB'):
        raise ValueError('Source evidence is not bound to current audio')
    if needs_source and result.get('inference_device')=='cuda' and source_report.get('device')!='cuda':
        raise RuntimeError('GPU-only：来源检测没有使用 CUDA，未接受 CPU 缓存结果。')
    write_json(folder/'source_detector_comparison.json',source_report)
    from audio_lab.source_policy import apply_profile
    from audio_lab.source_activity import speech_evidence,guard_candidate
    from audio_lab.conversation_judge import audio_input
    policy=json.loads((Path(__file__).parent/'models/source-detectors/pella/source_policy.json').read_text(encoding='utf-8'))
    screened=apply_profile(source_report,policy)
    sources={n:guard_candidate(screened.get('candidates',{}).get(n,{'judgment':'Unknown','reason':'source_evidence_unqualified'}),
                speech_evidence(audio_input(folder/(n+'.wav')))) for n in 'AB' if 'human_'+n.lower() in active}
    revised=copy.deepcopy(result);reviews={}
    try:
        for key in quality:
            write_json(folder/'analysis_progress.json',{'phase':'five_field_reasoning','criterion':key})
            comparison=copy.deepcopy(result)
            comparison['task_profile']={**comparison['task_profile'],'required_answers':['overall']}
            review=evaluate(folder,comparison,output=folder/'five_field'/key,call=call,criterion=key,keep_model_loaded=True)
            reviews[key]=review
            revised['judgments'][key]={'judgment':review['choice'],'reason':review.get('text') or review.get('error'),
                                      'source':PROTOCOL,'uncertainty':'model_evidence_candidate'}
    finally:
        if call is None and quality:
            from audio_lab.local_reasoner import request
            from audio_lab.overall_delivery_review import MODEL
            request('/api/generate',{'model':MODEL,'keep_alive':0,'stream':False},timeout=30)
    for n in 'AB':
        if 'human_'+n.lower() not in active:continue
        revised['judgments']['human_'+n.lower()]={'judgment':{'AI':'AI','human':'真人'}.get(sources[n]['judgment'],'Unknown'),
            'source':'screened_pella_with_speech_activity','uncertainty':'screened_candidate',
            'reason':sources[n]['reason']}
    if 'speaker' in active:
        revised['judgments']['speaker']={'judgment':reference_choice,'source':'bound_role_reference_consensus',
            'uncertainty':'model_evidence_candidate' if reference_choice!='Unknown' else 'high'}
    revised['judgments']={k:revised['judgments'][k] for k in active}
    complete=all(v['judgment']!='Unknown' for v in revised['judgments'].values())
    record={'protocol':PROTOCOL,'question_identity':identity,'audio_sha256':hashes,'source_notes_sha256':notes_sha,
        'implementation_sha256':fingerprint(),'reviews':reviews,'source_candidates':sources,
        'source_report_sha256':hashlib.sha256(json.dumps(source_report,sort_keys=True).encode()).hexdigest(),
        'answers':{k:revised['judgments'][k]['judgment'] for k in active},
        'state':'candidate_ready' if complete else 'unresolved','text':reviews.get('overall',{}).get('text'),
        'production_accuracy_validated':False,**({'reference_evidence_sha256':reference_digest} if 'speaker' in active else {})}
    revised.update(five_field_review=record,state=record['state'],source_evidence=source_report,
                   source_candidates=sources,validated_for_live_auto_submit=False)
    write_json(folder/'five_field_review.json',record)
    write_json(folder/'conversation_review.json',revised)
    write_json(folder/'analysis_progress.json',{'phase':'complete','state':record['state'],
        'missing':[k for k,v in record['answers'].items() if v=='Unknown']})
    return revised


def load_review(folder,result):
    try:
        folder=Path(folder);row=json.loads((folder/'five_field_review.json').read_text(encoding='utf-8'))
        identity,hashes,notes,notes_sha=current_sources(folder,result)
        if (row['protocol']!=PROTOCOL or row['state']!='candidate_ready' or row['question_identity']!=identity
            or row['audio_sha256']!=hashes or row['source_notes_sha256']!=notes_sha
            or row['implementation_sha256']!=fingerprint() or row!=result.get('five_field_review')):return None
        active=tuple(k for k in REVIEW_KEYS if k in result.get('task_profile',{}).get('required_answers',[]))
        from conversation_schema import supported
        if not supported(active):return None
        if row['answers']!={k:result['judgments'][k]['judgment'] for k in active}:return None
        if 'speaker' in active:
            from audio_lab.reference_conversation_evidence import bound_choice
            choice,digest=bound_choice(folder)
            if choice=='Unknown' or row.get('reference_evidence_sha256')!=digest or row['answers']['speaker']!=choice:return None
        for key in (k for k in QUALITY_KEYS if k in active):
            review=row['reviews'][key]
            checks=review.get('order_checks',[])
            if (not review.get('order_consistent') or review.get('choice')!=row['answers'][key]
                or review.get('audio_sha256')!=hashes or review.get('source_notes_sha256')!=notes_sha
                or len(checks)!=2 or [r['order'] for r in checks]!=[['A','B'],['B','A']]):return None
            for check in checks:
                decision=check.get('result') or {}
                choice=decision.get('choice')
                mapped=choice if check['order']==['A','B'] else {'A':'B','B':'A'}.get(choice,choice)
                if mapped!=row['answers'][key] or decision.get('uncertainty')=='high':return None
        if 'overall' in active and result.get('task_profile',{}).get('rationale_required',True) and (row['text']!=row['reviews']['overall'].get('text') or not isinstance(row['text'],str) or not 50<=len(row['text'])<=240):return None
        source=json.loads((folder/'source_detector_comparison.json').read_text(encoding='utf-8'))
        if row['source_report_sha256']!=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest():return None
        return {'basis':'local_five_field_evidence_review','choice':row['answers'].get('overall'),'text':row['text'],
                'criterion_choices':{k:row['answers'][k] for k in KEYS[:2] if k in active},'quality_validation':{'qualified':False},
                'audio_sha256':hashes,'question_identity':identity}
    except (OSError,ValueError,KeyError,TypeError):return None


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args()
    from audio_lab.local_service import ensure_service
    ensure_service(Path(__file__).resolve().parents[1])
    from audio_lab.audio_device_lock import reserve_audio_gpu
    with reserve_audio_gpu(timeout=900):
        result=finalize(args.folder,json.loads((args.folder/'conversation_review.json').read_text(encoding='utf-8')))
    print(json.dumps(result['five_field_review'],ensure_ascii=True))
