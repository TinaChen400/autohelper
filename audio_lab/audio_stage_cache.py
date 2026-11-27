"""Validate complete audio checkpoints before skipping model loading."""
import json
import hashlib
from pathlib import Path


def complete_note_cache(source,notes,sections,device):
    if source is None:return None
    for name,windows in sections.items():
        expected=[(a,b) for a,b,_ in windows]
        actual=[(r.get('start'),r.get('end')) for r in notes.get(name,[])]
        if actual!=expected:return None
    try:runtime=json.loads((Path(source)/'audio_model_runtime.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):return None
    actual=runtime.get('model_device','')
    if not isinstance(actual,str):return None
    if device=='cuda' and not actual.startswith('cuda'):return None
    if device=='cpu' and actual!='cpu':return None
    return runtime


def phrase_cache(folder,hashes,device,model_source):
    try:
        row=json.loads((Path(folder)/'phrase_interruption_check.json').read_text(encoding='utf-8'))
        if (row.get('audio_sha256')!=hashes or row.get('device')!=device
                or row.get('model_source_sha256')!=hashlib.sha256(Path(model_source).read_bytes()).hexdigest()):return None
        if any(row.get('candidates',{}).get(n,{}).get('answer_valid') is not True
               or row['candidates'][n].get('generated_token','').strip().lower() not in ('yes','no') for n in 'AB'):return None
        return row
    except (OSError,ValueError,TypeError):return None
