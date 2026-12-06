"""Persistent V2 subtype names, bound only to a verified actual schema."""
import hashlib,json
from pathlib import Path
from functools import lru_cache

REGISTRY=Path(__file__).resolve().parent/'assets/task_type_snapshots/v2_conversation_subtypes.json'

@lru_cache(maxsize=1)
def registry():return json.loads(REGISTRY.read_text(encoding='utf-8'))

def classify(screen):
    from rating_reader import judgment_name
    rows=screen.get('rows',[])
    if (not screen.get('overall_only') or not screen.get('rationale_required')
            or len(rows)!=1 or rows[0].get('key')!='overall'):return None
    options={judgment_name(n) for n in rows[0].get('options',{})}
    for item in registry()['subtypes']:
        if item['id']=='overall_preference_rationale' and item['v2_enabled'] and options==set(item['choices']):
            return {**item,'parent_id':registry()['parent_id'],'parent_name':registry()['parent_name']}
    return None

def bind(flow,screen):
    item=classify(screen)
    if item is None:return
    row={**item,'identity':dict(flow.identity),'actual_form_verified':True,
         'registry_sha256':hashlib.sha256(REGISTRY.read_bytes()).hexdigest()}
    if row==getattr(flow,'v2_task_subtype',None):return
    from audio_lab.durable_io import write_json
    write_json(flow.folder/'v2_task_subtype.json',row)
    flow.v2_task_subtype=row
    flow.log('task_subtype_bound',subtype_id=item['id'],subtype_number=item['number'],actual_form_verified=True)
