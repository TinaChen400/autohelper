"""Short style explanations from qualified, same-question observations only."""
import hashlib,json
from pathlib import Path

PHRASES={
 'pace_slower':('{w} takes its time, which fits the slower pace requested.', 'The slower delivery in {w} suits this passage.', '{w} gives the lines more time, as requested.'),
 'pitch_level':('{w} keeps the pitch level, which fits the deadpan delivery.', 'The flatter delivery in {w} suits the dry tone requested.', '{w} holds the pitch steadier, as this voice needs.'),
 'emotion_restrained':('{w} sounds more restrained, which suits the dry tone requested.', 'The restraint in {w} fits the requested tone better.'),
 'emotion_indignant':('{w} has more bite in the voice, fitting the annoyed tone.', 'The irritation comes through more strongly in {w}.'),
 'emphasis_punchy':('The sharper emphasis in {w} fits the delivery requested.', '{w} puts more punch into the key phrases.'),
 'timbre_bright':('{w} has the brighter edge the voice description calls for.', 'The brighter tone in {w} is closer to the requested voice.'),
 'accent_southern':("{w}'s drawl is closer to the accent requested.", 'The drawl in {w} fits this voice description better.'),
}


def build_style_reason(folder,choice,identity,*,recent=(),minimum=20):
    from audio_lab.task_context import normalize_voice_design
    folder=Path(folder)
    d=json.loads((folder/'verified_style_observations.json').read_text(encoding='utf-8'))
    context=normalize_voice_design(json.loads((folder/'task_context.json').read_text(encoding='utf-8')))
    instructions=context.get('voice_style_instructions','')
    instruction_hash=hashlib.sha256(instructions.encode()).hexdigest()
    hashes={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'}
    if (choice not in ('A','B') or d.get('protocol')!='verified-style-observations-v1'
            or d.get('qualified_for_comments') is not True or d.get('audio_sha256')!=hashes
            or d.get('instructions_sha256')!=instruction_hash
            or d.get('question_identity')!=json.loads(json.dumps(identity))):
        raise ValueError('Style explanation lacks qualified same-question audio evidence')
    items=[r for r in d.get('observations',[]) if r.get('preferred')==choice and r.get('verified') is True
           and r.get('authority') in ('explicit_user_listening_review','calibrated_audio_evaluator')
           and r.get('kind') in PHRASES and r.get('basis') and r['basis'].lower() in instructions.lower()]
    if not items:raise ValueError('No verified style difference supports the selected choice')
    options=[(r,phrase.format(w=choice)) for r in items for phrase in PHRASES[r['kind']]]
    options=[(r,t) for r,t in options if minimum<=len(t)<=220]
    if not options:raise ValueError('Style reason cannot meet the actual length constraint')
    cached=folder/'grounded_comment.json'
    if cached.exists():
        old=json.loads(cached.read_text(encoding='utf-8'))
        if (old.get('comment_protocol')=='qualified-style-brief-v1' and old.get('audio_sha256')==hashes
                and old.get('question_identity')==json.loads(json.dumps(identity)) and old.get('choice')==choice
                and old.get('instructions_sha256')==instruction_hash and old.get('text') in [t for _,t in options]):return old
    seed=int(hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:8],16)%len(options)
    options=options[seed:]+options[:seed]
    r,text=next(((r,t) for r,t in options if t not in recent),options[0])
    return {'text':text,'choice':choice,'criterion':'instruction_following','evidence_kind':r['kind'],
            'basis':r['basis'],'audio_sha256':hashes,'question_identity':identity,
            'instructions_sha256':instruction_hash,'comment_protocol':'qualified-style-brief-v1'}
