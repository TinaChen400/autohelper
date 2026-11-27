"""Reference-persona analysis never emits the standard five-question answers."""
import json
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def add_rationale_preview(result):
    """Format existing role votes during analysis, without new audio claims."""
    choice=result.get('judgment')
    if choice not in ('A','B'):return result
    checks=result.get('role_checks',[])
    roles=[str(role) for role in (1,2) if any(str(row.get('speaker'))==str(role) for row in checks)
           and all(row.get('judgment')==choice for row in checks if str(row.get('speaker'))==str(role))]
    if roles:
        subject='Both speakers sound' if roles==['1','2'] else 'Speaker '+roles[0]+' sounds'
        result['rationale_preview']=subject+' more like the reference '+('voices' if len(roles)==2 else 'voice')+' in '+choice+'.'
        result['rationale_preview_basis']='existing_role_comparisons'
    return result


def run(folder):
    from audio_lab.durable_io import write_json
    from audio_lab.reference_voice_evidence import analyze
    folder=Path(folder)
    settings=json.loads((folder/'task_variant.json').read_text(encoding='utf-8'))
    from audio_lab.speaker_verification import BACKEND
    if settings.get('identity_backend')==BACKEND:
        from audio_lab.runtime_health import review_reference
        review=review_reference(folder,ROOT,backend=BACKEND)
        identity=json.loads((folder/'identity.json').read_text(encoding='utf-8'))
        fields=dict(identity)
        complete={'prompt','run'}<=fields.keys() and all(str(fields[k]).isdigit() and len(str(fields[k]))>=5 for k in ('prompt','run'))
        # Short references can be valid enrollment inputs even when there is
        # not enough speech for an additional disjoint-half diagnostic.
        issues=[r for r in review.get('reference_input_checks',[]) if r['status']=='inconsistent_reference']
        choice=review.get('judgment','Unknown') if complete and not issues else 'Unknown'
        result={**review,'variant':'reference_persona','pipeline_version':3,'identity_backend':BACKEND,
            'judgment':choice,'model_judgment':review.get('judgment','Unknown'),'question_identity':identity,
            'criterion':'Persona Likeness','state':'candidate_ready' if choice in ('A','B') else 'uncertain',
            'role_checks':review.get('checks',[]),'submitted':False,'complete_question_identity':complete,
            'decision_basis':'speaker_embedding_order_consensus' if choice in ('A','B') else 'unresolved',
            'confidence':'relative_speaker_likeness' if choice in ('A','B') else 'unresolved',
            'reference_input_issues':issues}
        add_rationale_preview(result)
        write_json(folder/'reference_result.json',result)
        return result
    from audio_lab.reference_decision import reference_names,similarity_inference
    references=reference_names(folder)
    names=(*references,'A','B')
    hashes={name:hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest() for name in names}
    analyze(folder)
    evidence=json.loads((folder/'reference_similarity_evidence.json').read_text(encoding='utf-8'))
    from audio_lab.reference_audit import audit
    # Tiny synthetic evidence in protocol tests may omit raw windows.
    stability=(audit(evidence,references) if all('windows' in evidence.get('conversations',{}).get(n,{}) for n in ('A','B')) else None)
    identity=json.loads((folder/'identity.json').read_text(encoding='utf-8'))
    fields=dict(identity)
    complete_id={'prompt','run'}<=fields.keys() and all(
        str(fields[key]).isdigit() and len(str(fields[key]))>=5 for key in ('prompt','run'))
    metadata=folder/'task_variant.json'
    settings=json.loads(metadata.read_text(encoding='utf-8')) if metadata.exists() else {}
    allow_inference=settings.get('allow_similarity_inference') is True
    unchanged=all(hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest()==hashes[name] for name in names)
    review={'judgment':'NotRun','checks':[]};basis='unresolved';inference=None;choice='Unknown';skipped=False
    if unchanged and complete_id and allow_inference and settings.get('reference_review_policy')=='similarity_first':
        evidence=json.loads((folder/'reference_similarity_evidence.json').read_text(encoding='utf-8'))
        candidate=similarity_inference(evidence,references)
        if candidate['judgment'] in ('A','B') and all(
                row['difference']>1e-6 if candidate['judgment']=='A' else row['difference']< -1e-6
                for row in candidate['roles']):
            inference=candidate;choice=candidate['judgment'];basis='similarity_inference';skipped=True
    if unchanged and complete_id and not skipped:
        from audio_lab.runtime_health import review_reference
        review=review_reference(folder,ROOT)
        write_json(folder/'reference_role_review.json',review)
        unchanged=all(hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest()==hashes[name] for name in names)
        choice=review['judgment'] if unchanged else 'Unknown'
        basis='model_order_consensus' if choice in ('A','B') else 'unresolved'
    if choice=='Unknown' and unchanged and complete_id and allow_inference:
        evidence=json.loads((folder/'reference_similarity_evidence.json').read_text(encoding='utf-8'))
        inference=similarity_inference(evidence,references)
        choice=inference['judgment']
        if choice in ('A','B'):basis='similarity_inference'
    unchanged=all(hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest()==hashes[name] for name in names)
    if not unchanged:choice='Unknown';basis='unresolved'
    result={'variant':'reference_persona','pipeline_version':2,'judgment':choice,
            'question_identity':identity,
            'criterion':'Persona Likeness','state':'candidate_ready' if choice in ('A','B') else 'uncertain',
            'role_checks':review['checks'],'submitted':False,'audio_sha256':hashes,
            'sources_unchanged':unchanged,'complete_question_identity':complete_id,
            'model_judgment':review['judgment'],'decision_basis':basis,
            'runtime_unavailable':review.get('runtime_unavailable',False),
            'runtime':review.get('runtime'),
            'runtime_error':review.get('runtime_error'),
            'cpu_error':review.get('cpu_error'),
            'inference':inference,'model_review_skipped':skipped,
            'window_stability':stability,
            'confidence':'tentative' if basis=='similarity_inference' else 'model_consensus' if choice in ('A','B') else 'unresolved'}
    add_rationale_preview(result)
    write_json(folder/'reference_result.json',result)
    return result


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),ensure_ascii=True))
