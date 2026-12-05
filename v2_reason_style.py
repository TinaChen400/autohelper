"""Short rubric guidance and local wording checks; never another model call."""
import re

GUIDANCE=(
 'Write 1-2 casual English sentences, 50-180 ASCII characters, at most 32 words. '
 'Explain ONE or TWO concrete heard traits: natural pauses/rhythm, replies and turn timing, '
 'stress or how the voice rises/falls, pace, emotion fitting the words, pronunciation, or skipped/garbled/cut-off words. '
 'Use only current facts; turn-taking needs two speakers and actual turn evidence. '
 'Say what A/B does, not just more natural, consistent or better. '
 'For A/B give its supported advantage; for Both Good explain specific strengths in BOTH; '
 'for Both Bad explain actual faults in BOTH with no clear winner. Both means versions A/B, never Both speakers. Different strengths can support a tie. '
 'Vary the opening and sentence shape naturally; no fixed template, stock ending or outcome rotation. '
 'No delivery, intonation, prosody, consistent/consistently, constant, engaging, comfortable, '
 'attention, enjoyment, effective, convey or generic important points. '
 'Examples and prior wording are language hints only, never new audio evidence.')

CONCRETE=re.compile(r'\b(?:paus\w*|gap\w*|rhythm\w*|pac\w*|rush\w*|slow\w*|drag\w*|tone\w*|'
    r'emotion\w*|warm\w*|kind\w*|calm\w*|gentl\w*|excit\w*|stress\w*|emphas\w*|word\w*|'
    r'pronounc\w*|pronunc\w*|slur\w*|stumbl\w*|garbl\w*|cut\w*|skip\w*|repl\w*|respond\w*|'
    r'respons\w*|turn\w*|overlap\w*|laugh\w*|sigh\w*|breath\w*|hesitat\w*|flat\w*|'
    r'flow\w*|clear\w*|chop\w*|connect\w*|reassur\w*|express\w*|pitch|rise\w*|fall\w*)\b',re.I)

SHAPES=('Lead with the specific A/B contrast.', 'Name the preferred clip, then one concrete contrast.',
        'Begin with the supported pacing or tone observation.', 'Use one short contrast sentence.',
        'Put the audible reason before the preference.', 'Describe the supported reaction or pause first.')

def valid(text):
    return (isinstance(text,str) and 50<=len(text)<=180 and all(32<=ord(c)<=126 for c in text)
            and not re.search(r'\b(?:constant\w*|consisten\w*|delivery|based on)\b',text,re.I)
            and len(text.split())<=32)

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
