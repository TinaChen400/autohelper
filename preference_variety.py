"""Verified wording history; never used to choose A or B."""
import json
from pathlib import Path
from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parent

def location(flow):
    override=getattr(flow,'preference_history_path',None)
    if isinstance(override,(str,Path)):return Path(override)
    raw=getattr(flow,'audio_folder',None)
    if not isinstance(raw,(str,Path)):return None
    folder=Path(raw)
    if folder.is_relative_to(ROOT/'audio_lab/sessions'):return ROOT/'artifacts/preference_variety_history.json'
    return folder/'preference_variety_history.json'

def key(flow):
    raw=getattr(flow,'audio_folder',None)
    if not isinstance(raw,(str,Path)):return str(id(flow))
    folder=Path(raw)
    try:
        session=json.loads((folder/'session.json').read_text(encoding='utf-8'))
        identity=session.get('task_tracking',{}).get('task_id')
        if identity:return str(identity)
    except (OSError,ValueError,TypeError):pass
    return str(folder.resolve())

def read(flow):
    if location(flow) is None:return {'rows':[],'plans':{}}
    try:return json.loads(location(flow).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {'rows':[],'plans':{}}

def recent_texts(flow):
    current=key(flow)
    saved=[r['text'] for r in read(flow).get('rows',[]) if r.get('key')!=current and r.get('text')]
    return tuple(dict.fromkeys([*saved,*getattr(flow,'recent_justifications',())]))[-20:]

def remember(flow,winner,text):
    if location(flow) is None:return
    data=read(flow);current=key(flow)
    rows=[r for r in data.get('rows',[]) if r.get('key')!=current]
    data['rows']=[*rows,{'key':current,'choice':winner,'text':text,'state':'text_verified'}][-64:]
    path=location(flow);path.parent.mkdir(parents=True,exist_ok=True);write_json(path,data)

def weak_choice(delivery,flow):
    """Compatibility entry point: history must never change an audio vote."""
    return dict(delivery)
