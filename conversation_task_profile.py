"""Route the compact conversation Elo variant without changing other tasks."""
import hashlib,re

def no_reference_start_profile(lines):
    """Authorize listening from explicit instructions, not an assumed form."""
    text=' '.join(t.lower() for _,t,s in lines if s>=.8)
    from v2_policy import enabled,recognize
    if enabled():
        evidence=recognize(text)
        if evidence['accepted']:
            return {'id':'no_reference_conversation_listen_first_v2','capture_order':['A','B'],
                    'form_confirmation':'parallel_with_analysis','expected_form':'overall_preference_with_rationale',
                    'output_schema_confirmed':False,'recognition':evidence}
    compact=re.sub('[^a-z0-9]','',text)
    if any(s in compact for s in ('referencevoices','speaker1reference','whoisspeaking')):return None
    if any(s in compact for s in ('conversationalresponsiveness','conversationalnaturalness',
                                  'humanlikeness','speakersimilarity','pronunciationaccuracy')):return None
    if not all(s in compact for s in ('twoversions','sameconversation','speaker1','speaker2',
                                      'notranscript','judgeonlywhatyouhear')):return None
    return {'id':'no_reference_conversation_listen_first_v1',
            'capture_order':['A','B'],'form_confirmation':'after_complete_recordings',
            'expected_form':'overall_preference_with_rationale','output_schema_confirmed':False}

def delivery_profile(lines):
    text=' '.join(str(row['text']) for row in lines if row.get('score',0)>=.8)
    compact=re.sub('[^a-z0-9]','',text.lower())
    legacy=any(label in compact for label in (
        'conversationalresponsiveness','conversationalnaturalness','humanlikeness',
        'speaker similarity'.replace(' ','')))
    title='ttsmultiturnconversationelo' in compact
    layout=all(label in compact for label in (
        'conversationa','conversationb','comparethetwoconversations',
        'rationaleforoverallpreference'))
    delivery='notwhichvoicesyoulikeortheaudioquality' in compact
    narrator='singlenarratorvoice' in compact
    # A mode/task title alone cannot distinguish its different question types.
    from v2_policy import enabled,recognize
    approximate=enabled() and recognize(text)['accepted']
    if legacy or not ((layout and (title or delivery)) or approximate):return None
    minimum=re.search(r'minimum\s*(\d+)\s*characters',text,re.I)
    return {'id':'multiturn_conversation_elo_delivery' if delivery else 'multiturn_conversation_elo_overall','version':2,
            'task_mode':'conversation_ab','question_variant':'overall_preference_with_delivery_rationale' if delivery else 'overall_preference_with_rationale',
            'scope':'spoken_delivery' if delivery else 'conversation_overall','required_answers':['overall'],
            'speaker_mode':'single_narrator' if narrator else 'two_speaker',
            'minimum_characters':int(minimum.group(1)) if minimum else None,
            'instruction_text':text,'instruction_sha256':hashlib.sha256(text.encode()).hexdigest(),
            'recognition_basis':'complete_layout_and_task_title' if title else 'complete_layout_and_explicit_delivery_instruction'}

def new_unheard_delivery_page(lines):
    rows=[{'text':text,'score':score} for _,text,score in lines]
    if delivery_profile(rows) is None:return False
    text=' '.join(row['text'] for row in rows if row['score']>=.8).lower()
    compact=re.sub('[^a-z0-9]','',text)
    return (len(re.findall(r'heard\s*0\s*%',text))==2
            and 'startlistening' in compact and 'unlocksafterbothconversationsareheardinfull' in compact)
