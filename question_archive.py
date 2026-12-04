"""On-demand metadata-only history: never plays audio or changes live answers."""
import hashlib,json
from pathlib import Path


def read(path):
    try:
        if path.stat().st_size>4*1024*1024:return {}
        value=json.loads(path.read_text(encoding='utf-8'))
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):return {}


def snapshot(root):
    root=Path(root);path=root/'assets/task_type_snapshots/overall_preference_rationale.json'
    policy=read(path)
    if policy:
        policy['snapshot_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        policy['provenance']='当前登记的流程配置；历史实际运行模型以该题运行证据为准。'
    return policy


def identity(path):
    try:
        value=json.loads(path.read_text(encoding='utf-8'))
        value=dict(value)
        return {key:str(value[key]) for key in ('prompt','run')} if all(value.get(k) for k in ('prompt','run')) else {}
    except (OSError,ValueError,TypeError,KeyError):return {}


def attempt(folder,policy):
    review=read(folder/'conversation_review.json');record=read(folder/'comparison.json')
    profile=read(folder/'task_profile.json') or review.get('task_profile',{})
    marker=identity(folder/'identity.json')
    if not marker:
        track=record.get('task_tracking',{})
        for candidate in (track.get('question_marker'),track.get('identity'),record.get('question_marker')):
            try:values=dict(candidate or ())
            except (TypeError,ValueError):continue
            if all(values.get(k) for k in ('prompt','run')):
                marker={k:str(values[k]) for k in ('prompt','run')};break
    schema=read(folder/'submission_schema.json')
    rationale=read(folder/'overall_rationale.json')
    failure=read(folder/'failure.json')
    stronger=read(folder/'direct_overall_resolution.json')
    reasoner=read(folder/'reasoner_runtime.json')
    known=(profile.get('id') in policy.get('profile_ids',[]) and profile.get('required_answers')==['overall'])
    kind=policy.get('id') if known else 'unclassified'
    name=policy.get('name') if known else '题型待核对（查看原始字段）'
    choice=(review.get('judgments',{}).get('overall',{}).get('judgment')
            or record.get('remote_ratings',{}).get('overall',{}).get('judgment'))
    readback=read(folder/'rationale_readback.json')
    readback_here=(rationale.get('state')=='filled_verified' and readback.get('expected')==rationale.get('text')
                   and (folder/'overall_rationale_verified.png').exists())
    state=('理由已读回' if readback_here else
           '失败/已保留' if failure else review.get('state') or
           record.get('question_progress',{}).get('label') or '记录未完成')
    models=[]
    if stronger.get('model'):models.append(stronger['model']+'（强音频复核）')
    if reasoner.get('name'):models.append(reasoner['name']+'（文字推理）')
    if review.get('direct_audio_listening'):models.append('Gemma 音频笔记（具体版本见运行证据/题型配置）')
    screenshots=[str(folder/name) for name in ('overall_rationale_verified.png','before_fill.png','fast_start_failed.png') if (folder/name).exists()]
    return {'folder':str(folder),'attempt':folder.name,'identity':marker,'type_id':kind,'type_name':name,
            'updated_epoch':folder.stat().st_mtime,'state':state,'choice':choice,'rationale':rationale.get('text'),
            'failure':failure,'audio_sha256':review.get('audio_sha256') or rationale.get('audio_sha256') or {},
            'actual_model_evidence':models,'stronger_audio_triggered':bool(stronger.get('order_checks')),
            'automatic_submit':schema.get('auto_submit'),'rationale_readback':rationale.get('state'),
            'readback_verified_in_this_attempt':readback_here,
            'direction_validation':stronger.get('rationale_direction_validation'),
            'screenshots':screenshots,'rating_fields':profile.get('required_answers') or schema.get('required_keys'),
            'evidence_note':'模型列表只列档案可证明的记录；题型快照另外列出当前配置，不将当前配置冒充旧题实测。'}


def build(root,*,persist=False):
    root=Path(root).resolve();policy=snapshot(root);groups={}
    for parent in (root/'artifacts/conversation_auto',root/'audio_lab/sessions'):
        if not parent.is_dir():continue
        for folder in parent.iterdir():
            if not folder.is_dir() or folder.is_symlink():continue
            if not any((folder/name).exists() for name in ('identity.json','conversation_review.json','comparison.json','task_profile.json')):continue
            try:row=attempt(folder,policy)
            except (OSError,TypeError,AttributeError):continue
            marker=row['identity']
            key=f"{marker['prompt']}_{marker['run']}" if marker else 'unbound_'+folder.name
            groups.setdefault(key,[]).append(row)
    questions=[]
    for key,rows in groups.items():
        rows.sort(key=lambda r:(r['updated_epoch'],r['attempt']),reverse=True)
        typed=next((r for r in rows if r['type_id']!='unclassified'),rows[0])
        question={'key':key,'identity':rows[0]['identity'],'type_id':typed['type_id'],'type_name':typed['type_name'],
                  'latest':rows[0],'attempt_count':len(rows),'attempts':rows}
        question['latest_readback_result']=next((r for r in rows if r['readback_verified_in_this_attempt']),None)
        question['type_snapshot_sha256']=policy.get('snapshot_sha256') if typed['type_id']==policy.get('id') else None
        questions.append(question)
    questions.sort(key=lambda r:r['latest']['updated_epoch'],reverse=True)
    result={'schema_version':1,'scope':'metadata_only_read_only_history_no_answer_reuse',
            'type_snapshots':[policy] if policy else [],'questions':questions}
    if persist:
        destination=root/'artifacts/question_history';destination.mkdir(parents=True,exist_ok=True)
        from audio_lab.durable_io import write_json
        if policy:
            type_folder=destination/'type_snapshots';type_folder.mkdir(exist_ok=True)
            type_path=type_folder/(policy['snapshot_sha256']+'.json')
            if not type_path.exists():write_json(type_path,policy)
        write_json(destination/'index.json',result)
    return result


def save_question_snapshot(root,question):
    """Persist one explicitly viewed question, never fsync thousands on refresh."""
    destination=Path(root)/'artifacts/question_history';destination.mkdir(parents=True,exist_ok=True)
    target=destination/(hashlib.sha256(question['key'].encode()).hexdigest()+'.json')
    previous=read(target);saved=dict(question)
    if previous.get('type_snapshot_sha256'):
        saved['first_indexed_type_snapshot_sha256']=previous.get('first_indexed_type_snapshot_sha256') or previous['type_snapshot_sha256']
    if previous!=saved:
        from audio_lab.durable_io import write_json
        write_json(target,saved)
    return target
