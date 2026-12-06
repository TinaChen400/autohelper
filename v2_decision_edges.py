"""Derive one preference from explicit audible advantages, never a quota."""
import json
GUIDANCE=(
 'Output explicit relative edges BEFORE the final reason. context_edge is A/B only when supplied phrasing, '
 'question stress, tone or pacing better fits the actual words/exchange; otherwise none. '
 'flow_edge is A/B only for an evidenced advantage in pauses, reply timing, continuity or word clarity; otherwise none. '
 'A strength mentioned for only one version does not establish that the other lacks it. '
 'Generic engaging/dynamic, speed or variation alone establishes no edge. '
 'Decision rule: if all supported edges point to A, choose A; if all point to B, choose B, even for a small edge '
 'and even if BOTH versions are good. Good quality is not the same as no relative advantage. '
 'If edges point in opposite directions, tradeoff_winner records which benefit matters more across the conversation; '
 'none only for a genuinely balanced tradeoff explained in comparison. If no edges, tradeoff_winner must be none. '
 'tie_choice is ONLY the no-edge absolute quality outcome: Both Good needs positive support in each; '
 'Both Bad means both have disruptive speaking faults; Unknown means insufficient evidence. '
 'Similarity is not goodness: if both interrupt/cut up phrases or have other speaking faults, do not call them Both Good. '
 'The program derives the choice by this rule. In text explain that derived choice, not a contradictory tie. '
 'A comparison that merely lists two styles is incomplete; weigh their effect on the spoken context. '
 'Return comparison, evidence, context_edge, flow_edge, tradeoff_winner, tie_choice, uncertainty, text. '
 'Do not return a separate choice field.')

def schema(evidence):
    properties={'comparison':{'type':'string','minLength':40,'maxLength':360},'evidence':evidence}
    properties.update({n:{'type':'string','enum':['A','B','none']} for n in ('context_edge','flow_edge','tradeoff_winner')})
    properties.update(tie_choice={'type':'string','enum':['Both Good','Both Bad','Unknown']},
        uncertainty={'type':'string','enum':['low','medium','high']},text={'type':'string','minLength':50,'maxLength':180})
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}

def canonical(content):
    from audio_lab.conversation_judge import unique_object
    row=json.loads(content,object_pairs_hook=unique_object) if isinstance(content,str) else content
    required={'comparison','evidence','context_edge','flow_edge','tradeoff_winner','tie_choice','uncertainty','text'}
    if set(row)!=required:raise ValueError('优势比较字段不完整，未猜测总体选择')
    if any(row[n] not in ('A','B','none') for n in ('context_edge','flow_edge','tradeoff_winner')):
        raise ValueError('优势方向无效')
    if row['tie_choice'] not in ('Both Good','Both Bad','Unknown'):raise ValueError('平局质量依据无效')
    edges={row['context_edge'],row['flow_edge']}-{'none'}
    if not edges and row['tradeoff_winner']!='none':raise ValueError('没有具体优势，不能给出方向性偏好')
    if len(edges)==1:
        choice=next(iter(edges))
        if row['tradeoff_winner'] not in ('none',choice):raise ValueError('权衡方向与唯一具体优势冲突')
    elif len(edges)==2:choice=row['tradeoff_winner']
    else:choice='none'
    if choice=='none':choice=row['tie_choice']
    if row['uncertainty']=='high':choice='Unknown'
    return {k:(choice if k=='choice' else row[k]) for k in ('choice','uncertainty','evidence','comparison','text')}
