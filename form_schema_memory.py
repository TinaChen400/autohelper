"""Remember verified semantic forms, never answers or reusable coordinates."""
import hashlib
import json
from pathlib import Path


def remember_verified_form(root,schema,player_order=()):
    if not schema or not schema.get('basis','').startswith('complete_bordered_'):return None
    payload={'required_keys':sorted(schema['required_keys']),
             'factor_keys':sorted(schema.get('factor_keys',[])),
             'option_values':schema.get('option_values',{}),'player_order':list(player_order)}
    signature=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    path=Path(root)/'artifacts/form_schema_memory'/f'{signature}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    from audio_lab.durable_io import write_json
    write_json(path,{'signature':signature,'semantic_schema':payload,
                     'requires_fresh_two_frame_confirmation':True,
                     'contains_answers_or_coordinates':False})
    return signature
