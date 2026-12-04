"""Short A/B contrasts in the user's style, tied to current delivery evidence."""
import math
import hashlib
from difflib import SequenceMatcher
import re


def comparisons(winner,evidence,context=None):
    other='B' if winner=='A' else 'A'
    context=context or {}
    observed=evidence.get('delivery_observations',[])
    options=[]
    phrases={
        'too_fast':f'{other} speaks too fast. {winner} has a more natural pace.',
        'too_slow':f'{other} speaks too slowly for the material. {winner} has a more suitable pace.',
        'robotic':f'{other} sounds robotic. {winner} sounds more natural overall.',
        'unnatural_pacing':f'{other} speaks at an uneven pace. {winner} speaks more smoothly.',
        'tone_mismatch':f'{other}\'s tone does not match the content. {winner}\'s tone fits it better.',
    }
    for observation in observed:
        if observation.get('verified') is not True:continue
        cue=observation.get('cue');side=observation.get('side')
        if side==other and cue in phrases:options.append(phrases[cue])
        if (side==winner and cue=='better_turn_transition'
                and context.get('speaker_count',1)>=2):
            options.append(f'{winner} moves more smoothly to the next speaker. {other} sounds less connected.')
    # Equivalent everyday wordings for the same observed fact. History may
    # vary the words, never introduce a different listening claim.
    for observation in observed:
        if observation.get('verified') is not True:continue
        cue=observation.get('cue');side=observation.get('side')
        if side==other:
            variants={
                'too_fast':[f'{winner} has a more natural pace, while {other} sounds rushed.', f'The pace in {other} is too quick. I would go with {winner}.'],
                'too_slow':[f'{winner} keeps a more suitable pace. {other} drags the words out.', f'The pace feels too slow in {other}; {winner} fits the material more naturally.'],
                'robotic':[f'{winner} sounds more natural. There is a robotic feel to {other}.', f'I would pick {winner}. {other} sounds more like a machine.'],
                'unnatural_pacing':[f'{winner} flows more smoothly, while {other} has an uneven pace.', f'The pace keeps changing in {other}. {winner} sounds smoother.'],
                'tone_mismatch':[f'{winner} uses a tone that fits the words. {other} does not.', f'The tone in {other} feels out of place; {winner} suits the content more.'],
                'exaggerated_tone':[f'{other} sounds exaggerated to me, so I would go with {winner} here.', f'I would choose {winner}. The tone in {other} sounds overdone to me.', f'The tone sounds too exaggerated in {other}. I would pick {winner} here.'],
                'drawn_out':[f'{other} stretches the words out. I would pick {winner} in this comparison.', f'I would go with {winner}; the phrases in {other} sound too drawn out.', f'The words sound drawn out in {other}, so my choice here is {winner}.'],
                'flat_intonation':[f'{other} sounds flat. {winner} has more change in tone.', f'There is more change in tone in {winner}, while {other} sounds flat.'],
            }
            options.extend(variants.get(cue,[]))
        if side==winner:
            variants={
                'natural_emphasis':[f'{winner} puts the stress on the right words. That sounds more natural to me.', f'The word stress feels more natural in {winner}. I would choose it here.', f'I would go with {winner}; the important words get the right stress.'],
                'emotion_fits_content':[f'{winner} reads with feeling that fits the words. I would pick it here.', f'The feeling in {winner} fits what is being said. That gives it the edge for me.', f'I would choose {winner}. Its tone suits the meaning of the words.'],
                'fuller_articulation':[f'The words sound fuller in {winner}. I would go with it here.', f'{winner} gives the words a fuller sound, which I prefer here.', f'I would pick {winner} here for the fuller sound of the words.'],
                'suitable_tone':[f'{winner} has a tone that suits the words. I would pick it here.', f'The tone in {winner} fits what is being said, which I prefer here.', f'I would go with {winner}; its tone feels right for the words.'],
                'natural_pacing':[f'{winner} has a more natural pace. I would go with it here.', f'The pace feels more natural in {winner}, which I prefer here.', f'I would pick {winner} for the way it paces the words.'],
                'smooth_flow':[f'{winner} has a smoother flow from one phrase to the next.', f'The words flow more smoothly in {winner}. That is my pick here.', f'I would go with {winner}; the phrases flow more smoothly.'],
                'natural_pauses':[f'{winner} pauses in more natural places. That is why I would pick it.', f'The pauses fit the sentences more naturally in {winner}, which I prefer here.', f'I would go with {winner}; its pauses fit the flow of the words.'],
            }
            options.extend(variants.get(cue,[]))
    supported={o.get('cue') for o in observed if o.get('verified') is True and o.get('side')==winner}
    if {'natural_pauses','natural_emphasis','smooth_flow'}<=supported:
        options=[f'{winner} pauses more naturally, with clear word stress and a smoother flow.',
                 f'The pauses and word stress work well in {winner}. The phrases also flow smoothly.',
                 f'I would go with {winner}. Its pauses, word stress and flow sound more natural.',*options]
    other_cues={o.get('cue') for o in observed if o.get('verified') is True and o.get('side')==other}
    if 'suitable_tone' in supported and {'exaggerated_tone','drawn_out'}<=other_cues:
        options=[f'{winner} uses a tone that fits the words. {other} sounds overdone and stretches the phrases.',
                 f'{other} sounds exaggerated and drags the words out. I would pick {winner} for its more suitable tone.',
                 f'I would go with {winner}. Its tone fits the words, while {other} sounds overdone and drawn out.',*options]
    if {'fuller_articulation','natural_pacing'}<=supported:
        options=[f'{winner} sounds fuller, and the pace feels more natural to me.',
                 f'I would pick {winner} for the fuller sound and more natural pace.',
                 f'The words sound fuller in {winner}, with a pace that feels more natural.',*options]
    if options:return options
    # Pauses are measurable, but a pace comparison also needs evidence that
    # both clips speak essentially the same content, not just similar lengths.
    texts=evidence.get('paired_transcripts',{})
    tokens=lambda t:re.findall(r'[a-z]+',str(t).lower())
    a,b=tokens(texts.get(winner,'')),tokens(texts.get(other,''))
    if min(len(a),len(b))<5 or SequenceMatcher(None,a,b).ratio()<.9:return []
    try:
        x,y=evidence['timing'][winner],evidence['timing'][other]
        dx,dy=float(x['duration']),float(y['duration'])
        gx,gy=float(x['longest_quiet_gap']),float(y['longest_quiet_gap'])
        nx,ny=int(x['internal_quiet_gaps']),int(y['internal_quiet_gaps'])
        if not all(math.isfinite(v) and v>=0 for v in (dx,dy,gx,gy)) or min(dx,dy)<max(dx,dy)*.8:return []
        if ny-nx>=2:
            return [f'{other} has more long pauses. {winner} leaves fewer long breaks.', f'{winner} leaves fewer long breaks, while {other} pauses more often.', f'There are more long pauses in {other}. {winner} keeps going with fewer breaks.']
        if gy-gx>=.4:
            return [f'{other} has longer pauses. {winner} keeps a tighter pace overall.', f'{winner} keeps a tighter pace, while {other} leaves longer pauses.', f'The pauses in {other} last longer. I would go with the tighter pace in {winner}.']
    except (KeyError,TypeError,ValueError):pass
    return []


def choose_wording(options,recent):
    """Use unused wording first, then the least recently used equivalent."""
    from justification_content import varied_reason
    normalize=lambda text:re.sub(r'\b[AB]\b','clip',text).lower()
    history=[normalize(text) for text in recent]
    unused=[text for text in options if normalize(text) not in history]
    if unused:return varied_reason(unused,recent)
    # Once all equivalent phrasings occur in history, max-similarity is 1
    # for every candidate. A static tie-break then repeats the same sentence
    # forever. Recency keeps this a wording choice, without changing facts.
    return min(options,key=lambda text:max(i for i,old in enumerate(history)
                                           if old==normalize(text)))


def evidence_reason(winner,judgments,evidence,context=None,*,recent=()):
    """Use current observations or explicitly attributed model measurements.

    A naturalness predictor is not a diagnosis of pace, emotion or pronunciation.
    Fail closed when the selected side has no corresponding current evidence.
    """
    if winner not in ('A','B'):raise ValueError('Expected an A/B preference')
    # Current listening observations need no matching MOS score. The score
    # fallback below only applies when no specific observation is available.
    observed=comparisons(winner,evidence or {},context)
    if observed:
        fitting=[text for text in observed if len(text)>=50]
        return choose_wording(fitting or observed,recent)
    natural=judgments.get('naturalness') or judgments.get('overall',{})
    scores=natural.get('evidence',{})
    try:
        a,b=(float(scores[n]) for n in ('A','B'))
        if not all(math.isfinite(v) and 1<=v<=5 for v in (a,b)):
            raise ValueError('Invalid naturalness scores')
        if (winner=='A' and a<=b) or (winner=='B' and b<=a) or winner not in ('A','B'):
            raise ValueError('Selected side is not supported by naturalness scores')
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError('本题缺少支持该选项的有效自然度分数；未编造理由。') from exc
    other='B' if winner=='A' else 'A'
    # The predictor supports naturalness only, not invented pace/tone defects.
    options=[
        f"I'd pick {winner} here. It sounds more natural overall than {other}.",
        f"{other} sounds less natural overall, so I would go with {winner} here.",
        f"For me, {winner} sounds more natural overall. That is why I would pick it over {other}.",
        f"My choice is {winner}: the speech sounds more natural overall. I would put {other} behind it.",
        f"Between these two, I lean toward {winner} for how natural the speech sounds overall.",
        f"On naturalness, I would go with {winner}. It has the edge over {other} for me here.",
    ]
    index=int(hashlib.sha256(f'{winner}:{a:.3f}:{b:.3f}'.encode()).hexdigest()[:8],16)%len(options)
    ordered=options[index:]+options[:index]
    return choose_wording(ordered,recent)
