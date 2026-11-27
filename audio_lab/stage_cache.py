"""Reuse only successful stage outputs bound to the exact saved audio/context."""
import hashlib
import json
from pathlib import Path
import sys
try:
    from .durable_io import write_json
except ImportError:
    from durable_io import write_json


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def input_key(folder):
    folder=Path(folder);inputs={}
    for name in ('Input.wav','A.wav','B.wav','task_context.json','session.json'):
        if (folder/name).exists():inputs[name]=digest(folder/name)
    if not {'A.wav','B.wav'}<=inputs.keys():return None
    inputs['python']=sys.executable
    try:
        from .model_runtime import executable
    except ImportError:
        from model_runtime import executable
    inputs['naturalness_runtime']=executable('naturalness')
    inputs['sources']={path.name:digest(path) for path in Path(__file__).resolve().parent.glob('*.py')}
    return hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()


def output_path(folder,stage):
    return Path(folder)/('naturalness.json' if stage=='naturalness' else stage+'_report.json')


def load(folder):
    try:return json.loads((Path(folder)/'stage_cache.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def reusable(folder,stage,script,key):
    if key is None:return False
    entry=load(folder).get(stage,{})
    try:return (entry.get('input_key')==key and entry.get('script_hash')==digest(script)
                and entry.get('output_hash')==digest(output_path(folder,stage)))
    except OSError:return False


def remember(folder,stage,script,key):
    if key is None or not output_path(folder,stage).exists():return
    cache=load(folder)
    cache[stage]={'input_key':key,'script_hash':digest(script),'output_hash':digest(output_path(folder,stage))}
    write_json(Path(folder)/'stage_cache.json',cache)
