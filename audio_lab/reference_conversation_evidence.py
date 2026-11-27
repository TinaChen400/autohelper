"""Reuse the existing role-aware reference gate for a seven-field form."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def bound_choice(folder, *, refresh=False):
    from audio_lab.reference_gate import specialist_submission_allowed
    folder=Path(folder)
    identity=json.loads((folder/'identity.json').read_text(encoding='utf-8'))
    flow=SimpleNamespace(folder=folder,identity=identity)
    path=folder/'reference_result.json'
    try:row=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):row={}
    if refresh and not specialist_submission_allowed(flow,row):
        from audio_lab.reference_pipeline import run
        row=run(folder)
    if not specialist_submission_allowed(flow,row):
        return 'Unknown',None
    return row['judgment'],hashlib.sha256(path.read_bytes()).hexdigest()
