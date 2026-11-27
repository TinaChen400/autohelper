"""Resume only immutable, same-question, same-model-input audio sections."""
import hashlib,json
from pathlib import Path


def signature(folder,device,prompt):
    folder=Path(folder)
    return {'identity':json.loads((folder/'identity.json').read_text(encoding='utf-8')),
            'audio_sha256':{n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'},
            'device':device,'prompt':prompt,'version':1}


def load(folder,expected,*,with_source=False):
    folder=Path(folder)
    candidates=[folder]+sorted((p for p in folder.parent.iterdir() if p.is_dir() and p!=folder),reverse=True)[:60]
    for source in candidates:
        try:
            row=json.loads((source/'audio_notes_checkpoint.json').read_text(encoding='utf-8'))
            if row.get('signature')!=expected:continue
            notes=row['notes']
            if set(notes)!={'A','B'}:continue
            if any(not isinstance(r.get('text'),str) or not r['text'].strip()
                   or not 0<=r['start']<r['end'] for rows in notes.values() for r in rows):continue
            return (notes,source) if with_source else notes
        except (OSError,ValueError,TypeError,KeyError):continue
    empty={'A':[],'B':[]}
    return (empty,None) if with_source else empty
