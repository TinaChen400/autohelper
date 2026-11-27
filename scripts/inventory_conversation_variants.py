"""Inventory saved, observed conversation forms; never treat model keys as UI."""
import collections,json,re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
groups=collections.defaultdict(list)
unclassified=0
folders=list((ROOT/'artifacts/conversation_auto').iterdir())
for folder in sorted(folders):
    if not folder.is_dir():continue
    def read(name):
        try:return json.loads((folder/name).read_text(encoding='utf-8'))
        except (OSError,ValueError):return {}
    identity=read('identity.json')
    variant=read('task_variant.json');instructions=read('question_instructions.json')
    screen=read('rating_form_cache.json');prefetch=read('form_prefetch.json')
    source=None;keys=None
    if variant.get('variant')=='reference_persona':
        keys=variant.get('keys');source='task_variant.json'
    elif instructions.get('schema_guard_complete') is True and instructions.get('identity')==identity:
        keys=instructions.get('required_keys');source='question_instructions.json'
    elif screen.get('rows') and screen.get('submit_boxes'):
        keys=[r.get('key') for r in screen['rows']];source='rating_form_cache.json'
    elif prefetch.get('keys') and prefetch.get('identity')==identity:
        keys=prefetch['keys'];source='form_prefetch.json'
    if not keys or any(not isinstance(k,str) for k in keys):
        unclassified+=1;continue
    profile=read('task_profile.json')
    lines=instructions.get('lines',[]) or read('rationale_transcript_observation.json').get('lines',[])
    text=' '.join(r.get('text','') for r in lines if isinstance(r,dict) and r.get('score',0)>=.8)
    compact=re.sub('[^a-z]','',text.lower())
    rationale=(True if instructions.get('rationale_required') is True or screen.get('rationale_required') is True
               or 'rationaleforoverallpreference' in compact else None)
    refs=variant.get('reference_required',[])
    scope=('spoken_delivery' if 'notwhichvoicesyoulikeortheaudioquality' in compact else
           profile.get('scope') if profile.get('scope') in ('spoken_delivery','conversation_overall') else 'unspecified')
    narrator=bool(screen.get('single_narrator') or 'singlenarratorvoice' in compact)
    group=(tuple(sorted(set(keys))),rationale,len(refs) if 'speaker' in keys else 0,scope if set(keys)=={'overall'} else '',narrator)
    groups[group].append({'folder':folder.name,'identity':identity,'source':source})

result={'saved_folders':len(folders),'unclassified_folders':unclassified,'groups':[]}
for (keys,rationale,refs,scope,narrator),rows in sorted(groups.items(),key=lambda r:str(r[0])):
    identities={json.dumps(r['identity'],sort_keys=True) for r in rows if r['identity']}
    result['groups'].append({'keys':list(keys),'rationale_observed':rationale,'reference_count':refs,
        'scope':scope,'single_narrator':narrator,'folders':len(rows),'unique_prompt_run_pairs':len(identities),
        'examples':rows[-3:]})
output=ROOT/'artifacts/conversation_variant_inventory.json'
output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=True,indent=2))
