"""Reference-result validation shared by UI and headless audio workers."""
import json

def specialist_submission_allowed(flow,result):
    import hashlib,math
    from audio_lab.reference_decision import reference_names
    from audio_lab.speaker_identity_review import qualification,implementation_digest
    try:
        if (result.get('pipeline_version')!=3 or result.get('decision_basis')!='speaker_embedding_order_consensus'
            or result.get('judgment') not in ('A','B') or not result.get('order_stable')
            or result.get('reference_input_issues') or not result.get('sources_unchanged')
            or not result.get('complete_question_identity') or not (result.get('runtime') or {}).get('ready')
            or result.get('runtime_unavailable') or result.get('implementation_sha256')!=implementation_digest()
            or not qualification(result['model_sha256'])['qualified']
            or dict(result['question_identity'])!=dict(flow.identity)
            or dict(json.loads((flow.folder/'identity.json').read_text(encoding='utf-8')))!=dict(flow.identity)):return False
        names=reference_names(flow.folder);checks=result['role_checks'];orders=result['order_checks']
        if len(orders)!=2 or {tuple(r['order']) for r in orders}!={('A','B'),('B','A')}:return False
        if len(checks)!=2*len(names):return False
        for row in orders:
            roles=[c for c in checks if c['order']==row['order']]
            if {r['speaker'] for r in roles}!=set(range(1,len(names)+1)):return False
            scores={n:sum(r['scores'][n] for r in roles)/len(roles) for n in 'AB'}
            if not all(math.isfinite(v) and -1.001<=v<=1.001 for v in scores.values()):return False
            if any(abs(scores[n]-row['aggregate_scores'][n])>1e-6 for n in 'AB'):return False
            delta=scores['A']-scores['B']
            if abs(delta)<=1e-5 or ('A' if delta>0 else 'B')!=result['judgment'] or row['judgment']!=result['judgment']:return False
        return all(hashlib.sha256((flow.folder/(n+'.wav')).read_bytes()).hexdigest()==result['audio_sha256'][n]
                   for n in (*names,'A','B'))
    except (KeyError,TypeError,OSError,ValueError,ZeroDivisionError):return False

