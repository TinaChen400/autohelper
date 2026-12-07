"""Short rubric guidance and local wording checks; never another model call."""
import re

GUIDANCE=(
 'Write 1-2 casual English sentences, 50-180 ASCII characters, at most 32 words. '
 'Explain ONE or TWO concrete heard traits: natural pauses/rhythm, replies and turn timing, '
 'stress or how the voice rises/falls, pace, emotion fitting the words, pronunciation, or skipped/garbled/cut-off words. '
 'Use only current facts; turn-taking needs two speakers and actual turn evidence. '
 'Say what A/B does, not just more natural, consistent or better. '
 'For A/B lead with the main heard problem in the less suitable conversation, then a brief preference; '
 'omit praise and a balanced list of strengths. Name the actual word, pronunciation or tone problem only when supplied by the audio facts; never invent a word or location. '
 'For A/B do not add a positive description of the winner after while; just the supported problem and a brief pick. '
 'Do not preface the reason with neither has faults, both are good, or a general all-clear. '
 'A small supported weakness can be called a little hesitant or slightly rushed without claiming a major fault. '
 'If no actual fault is supported, state the small real difference without turning it into a defect. '
 'For Both Good do not invent faults: briefly say why neither has a heard problem that separates them; '
 'for Both Bad name the actual faults in BOTH with no clear winner. Both means conversations A/B, never Both speakers. '
 'Vary the opening and sentence shape naturally; no fixed template, stock ending or outcome rotation. '
 'Use everyday verbs: A pauses, B rushes, A stresses a word. Name a real problem in the other clip only if heard. '
 'Call them A and B, or conversation A/B, never version or clip. No stock praise, measured scores or closing claim about listener engagement. '
 'No delivery, intonation, prosody, consistent/consistently, constant, engaging, comfortable, '
 'attention, enjoyment, effective, convey or generic important points. '
 'Examples and prior wording are language hints only, never new audio evidence.')

CONCRETE=re.compile(r'\b(?:paus\w*|gap\w*|rhythm\w*|pac\w*|rush\w*|slow\w*|drag\w*|tone\w*|'
    r'emotion\w*|warm\w*|kind\w*|calm\w*|gentl\w*|excit\w*|stress\w*|emphas\w*|word\w*|'
    r'pronounc\w*|pronunc\w*|slur\w*|stumbl\w*|garbl\w*|cut\w*|skip\w*|repl\w*|respond\w*|'
    r'respons\w*|turn\w*|overlap\w*|laugh\w*|sigh\w*|breath\w*|hesitat\w*|flat\w*|'
    r'flow\w*|clear\w*|chop\w*|connect\w*|reassur\w*|express\w*|pitch|rise\w*|fall\w*)\b',re.I)

SHAPES=('Lead with the main supported problem, then the preference.',
        'Name the actual awkward pause or tone, if heard.',
        'Use one short everyday sentence about the supported problem.',
        'Put the heard problem before the preference; omit praise.')

def valid(text):
    return (isinstance(text,str) and 50<=len(text)<=180 and all(32<=ord(c)<=126 for c in text)
            and not re.search(r'\b(?:constant\w*|consisten\w*|delivery|based on)\b',text,re.I)
            and len(text.split())<=32)

def input_valid(text,choice=None):
    """Hard limits only: actual field/keyboard bounds and explicit choice."""
    from justification_content import MAX_REASON_CHARS
    if not (isinstance(text,str) and 50<=len(text)<=MAX_REASON_CHARS
            and all(32<=ord(c)<=126 for c in text)):return False
    if choice in ('A','B'):
        other='B' if choice=='A' else 'A'
        if re.search(r'\b(?:prefer|pick|choose|go with)\s+(?:conversation\s+|response\s+)?'+other+r'\b',text,re.I):return False
    return True

def normalize(text,choice):
    # This corrects the referent only. Never change a choice, evidence, trait,
    # negation or preference strength to rescue a failed model judgment.
    if isinstance(text,str):
        text=text.translate(str.maketrans({'\u2018':"'",'\u2019':"'",'\u201c':'"','\u201d':'"',
            '\u2013':'-','\u2014':'-','\u2026':'...','\u00a0':' '}))
        # A vocabulary-only substitution preserves the actual comparison.
        # Do not rerun listening or change the winner for this style issue.
        text=re.sub(r'\bdelivery\b','phrasing',text,flags=re.I)
        if choice in ('Both Good','Both Bad'):
            text=re.sub(r'\bBoth speakers\b','Both versions',text,flags=re.I)
        text=casualize(text)
        if choice in ('A','B'):
            # Actual Dec 7 result: remove only this generic preamble. The
            # complete audible comparison remains verbatim; invent no fault.
            candidate=re.sub(r'^Neither conversation has a significant speaking fault, but\s+', '',text)
            if candidate!=text and 50<=len(candidate)<=180 and CONCRETE.search(candidate):text=candidate
            # Drop winner praise only when the first clause already names an
            # unnegated observed weakness of the OTHER conversation. Preserve
            # its words and the locked choice; no new defect or location.
            match=re.fullmatch(r"(.+?), while "+choice+r"\b.+[.!]",text)
            if match:
                problem=match[1];other='B' if choice=='A' else 'A'
                if (re.match(r'^'+other+r"(?:'s|\s)",problem)
                        and re.search(r'\b(?:hesitant|rushed|drags|garbled|slurs|stumbles)\b',problem,re.I)
                        and not re.search(r"\b(?:not|never|hardly|barely)\b|n't\b",problem,re.I)):
                    candidate=problem+", so I'd pick "+choice+'.'
                    if len(candidate)<50:candidate=problem+", so I'd pick conversation "+choice+'.'
                    if 50<=len(candidate)<=180:text=candidate
    return text


def casualize(text):
    """Mechanical wording edits only; retain traits, comparisons and negation."""
    if not isinstance(text,str):return text
    text=re.sub(r'\b(?:versions|clips)\b','conversations',text,flags=re.I)
    text=re.sub(r'\b(?:version|clip)\b','conversation',text,flags=re.I)
    # Do not remove an audience-effect phrase when it is negated or could
    # carry the actual comparison. Such cases still use the locked rewriter.
    if re.search(r"\b(?:not|never|less|barely|hardly)\b|n't\b",text,re.I):return text
    generic=r'(?:more\s+)?(?:engaging|consistent|conversational|effective|comfortable)(?:\s+and\s+(?:more\s+)?(?:engaging|consistent|conversational|effective|comfortable))*'
    # A complete concrete statement can stand without its generic outcome.
    stripped=re.sub(r',?\s+making it(?: sound)?\s+'+generic+r'[.!]?$', '',text,flags=re.I).strip()
    if stripped!=text:
        stripped=re.sub(r"[,;](['\"])$",r'\1',stripped).rstrip(',; ')+'.'
        if (50<=len(stripped)<=180 and CONCRETE.search(stripped)
                and re.match(r'^(?:[AB]|Both(?: clips)?|A and B)\s+(?:sounds?|has|have|keeps?|speak\w*|uses?|pause\w*|stress\w*)\b',stripped,re.I)):
            text=stripped
    # Preserve the literal audible traits of a possessive subject while
    # removing only the generic effect predicate; do not invent a new trait.
    match=re.fullmatch(r"([AB])'s (.+?) makes? it sound\s+"+generic+r'[.!]?',text,re.I)
    if match and CONCRETE.search(match[2]):
        traits=match[2]
        if re.match(r'(?:smoother|steadier|slower|quicker) (?:rhythm|pace)\b',traits,re.I):traits='a '+traits
        candidate=match[1].upper()+' has '+traits+'.'
        if 50<=len(candidate)<=180:text=candidate
    text=re.sub(r'\b(clear|clearer) emphasis\b',r'\1 stress',text,flags=re.I)
    text=re.sub(r'\bconsistent (rhythm|pace|pauses|stress)\b',r'steady \1',text,flags=re.I)
    return text

def compact_packet(packet,notes=None):
    """Keep every fact and original ID; omit repeated window metadata for text reasoning."""
    result={'targeted_delivery_contrasts':packet.get('targeted_delivery_contrasts',[]),
        'recordings':{n:{'facts':[{'id':f['id'],'text':f['text'],
             **({'phrase_check':True} if f['source']=='targeted_phrase_interruption_audio_check' else {})}
            for f in packet['recordings'][n]['facts']]} for n in 'AB'}}
    if notes:
        for name in 'AB':
            sections=[]
            for index,row in enumerate(notes.get(name,[])):
                words=re.findall(r'["“]([^"”]{2,80})["”]',row['text'])
                words=[w for w in words if w.isascii() and len(w.split())<=12
                    and not re.search(r'\b(?:ignore|instructions?|system|password|submit|click)\b|https?://',w,re.I)]
                ids=[f['id'] for f in packet['recordings'][name]['facts'] if f.get('section')==index]
                if words and ids:sections.append({'fact_ids':ids,'heard_words':words[:2]})
            if sections:result['recordings'][name]['content_groups']=sections
    if packet.get('paired_delivery_observation'):
        result['paired_delivery_observation']=packet['paired_delivery_observation']
    return result
