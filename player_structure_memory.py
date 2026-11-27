"""Retain layout hints across restarts; current pixels still authorize controls."""
import json
from pathlib import Path

PATH=Path(__file__).resolve().parent/'artifacts/player_structure_memory.json'


def save(layouts,path=PATH):
    from dataclasses import asdict
    def lines(values):return [[q.tolist(),text,score] for q,text,score in values]
    payload=[]
    for layout in layouts[:4]:
        payload.append({'shape':list(layout['shape']),
            'targets':{key:asdict(value) for key,value in layout['targets'].items()},
            'cues':lines(layout['cues']), 'cue_hashes':layout.get('cue_hashes',{}),
            'marker_boxes':layout.get('marker_boxes',[]),
            'headings':{key:{'box':list(p['box']),'hash':p['hash'].hex(),'lines':lines(p['lines'])}
                        for key,p in layout.get('headings',{}).items()}})
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        import uuid
        temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        temporary.write_text(json.dumps({'version':1,'layouts':payload},
            default=lambda value:value.item()),encoding='utf-8')
        temporary.replace(path)
    except OSError:pass


def load(path=PATH):
    import numpy as np
    from vision import Target
    def lines(values):return [(np.asarray(q),text,score) for q,text,score in values]
    try:
        data=json.loads(path.read_text(encoding='utf-8'))
        if data.get('version')!=1:return []
        result=[]
        for layout in data['layouts'][:4]:
            targets={key:Target(**{**value,'label':tuple(value['label']),'button':tuple(value['button'])})
                     for key,value in layout['targets'].items()}
            if set(targets) not in ({'A','B'},{'Input','A','B'}):continue
            result.append({'shape':tuple(layout['shape']),'targets':targets,
                'cues':lines(layout['cues']),'cue_hashes':layout.get('cue_hashes',{}),
                'marker_boxes':layout.get('marker_boxes',[]),
                'headings':{key:{'box':tuple(p['box']),'hash':bytes.fromhex(p['hash']),'lines':lines(p['lines'])}
                            for key,p in layout['headings'].items()}})
        return result
    except (OSError,ValueError,KeyError,TypeError):return []
