"""Explicit v2 policy; never selected by the existing launcher."""
import os,re
from difflib import SequenceMatcher

def enabled():return os.environ.get('AUTOHELPER_WORKFLOW_V2')=='1'
MATCH_THRESHOLD=.60
COVERAGE_THRESHOLD=.60
STALL_SECONDS=10
START_ATTEMPTS=5
START_BUDGET=10

def registered_overall_profile(profile):
    """Equivalent actual single-overall schemas share the registered branch."""
    if (profile.get('required_answers')!=['overall'] or profile.get('scope') not in
            ('spoken_delivery','conversation_overall') or profile.get('rationale_required') is False):return profile
    delivery=profile['scope']=='spoken_delivery'
    return {**profile,'id':'multiturn_conversation_elo_delivery' if delivery else 'multiturn_conversation_elo_overall',
            'question_variant':'overall_preference_with_delivery_rationale' if delivery else 'overall_preference_with_rationale'}

def normalize(text):return re.sub('[^a-z0-9]','',text.lower())
def phrase_match(text,phrase):
    text=normalize(text);phrase=normalize(phrase)
    if phrase in text:return 1.
    if len(text)<len(phrase)*.65:return 0.
    # OCR tolerance inside short phrase windows; not whole-page edit distance.
    return max((SequenceMatcher(None,text[i:i+len(phrase)],phrase).ratio()
                for i in range(max(1,len(text)-len(phrase)+1))),default=0.)

def recognize(text):
    groups=[('pair',.25,('two versions','conversation A','conversation B')),
            ('conversation',.20,('same conversation','two conversations')),
            ('speakers',.15,('speaker 1','speaker 2')),
            ('goal',.25,('overall preference','judge only what you hear','judge how it is spoken')),
            ('rationale',.15,('rationale','briefly explain'))]
    hits={name:max(phrase_match(text,p) for p in phrases)>=.80 for name,_,phrases in groups}
    score=sum(weight for name,weight,_ in groups if hits[name])
    conflicts=[p for p in ('who is speaking','persona likeness','speaker similarity',
                           'closer to the reference','fit to the scene',
                           'conversational responsiveness','conversational naturalness')
               if phrase_match(text,p)>=.90]
    return {'accepted':score>=MATCH_THRESHOLD and hits['pair'] and hits['goal'] and not conflicts,
            'score':round(score,3),'threshold':MATCH_THRESHOLD,'hits':hits,'conflicts':conflicts}

def coverage(readings,total):
    if total<=0 or not readings:return {'ratio':0.,'start':None,'end':None}
    start=float(readings[0]['current']);end=start;previous=start;stamp=float(readings[0]['monotonic']);origin_stamp=stamp
    for row in readings[1:]:
        now=float(row['monotonic']);position=float(row['current'])
        if position<previous or position-start>now-origin_stamp+2.25:
            raise RuntimeError('v2 capture discontinuity: page clock reset/jumped')
        previous=position;stamp=now;end=max(end,position)
    return {'ratio':min(1.,max(0.,end-start)/total),'start':start,'end':end}
