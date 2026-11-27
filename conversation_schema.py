"""Verified inventories of known criteria, independent of row count."""
QUALITY=('responsiveness','naturalness','overall')
SOURCE=('human_a','human_b')
SEVEN=('speaker','pronunciation')+QUALITY+SOURCE
KNOWN=SEVEN

def supported(keys):
    return (bool(keys) and len(keys)==len(set(keys)) and set(keys)<=set(KNOWN)
            and (not set(keys).intersection(('speaker','pronunciation')) or set(keys)==set(SEVEN)))

def observed_profile(observed,identity):
    keys=observed.get('required_keys',[])
    if (not identity or observed.get('identity')!=identity or observed.get('schema_guard_complete') is not True
            or not supported(keys)):return None
    items=observed.get('rating_items',[])
    if {r.get('key') for r in items}!=set(keys) or len(items)!=len(keys):return None
    return {'id':'verified_adaptive_conversation_form','scope':observed.get('preference_scope','conversation_overall'),
            'required_answers':[k for k in KNOWN if k in keys],
            'speaker_mode':observed.get('speaker_mode','single_narrator' if observed.get('single_narrator') else 'two_speaker'),
            'rationale_required':observed.get('rationale_required') is True,
            'option_values':{r['key']:r.get('options',[]) for r in items},
            'instruction_text':' '.join(r.get('text','') for r in observed.get('lines',[]) if r.get('score',0)>=.8)}
