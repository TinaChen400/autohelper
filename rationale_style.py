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
            return [f'{other} has more long pauses. {winner} leaves fewer long breaks.']
        if gy-gx>=.4:
            return [f'{other} has longer pauses. {winner} keeps a tighter pace overall.']
    except (KeyError,TypeError,ValueError):pass
    return []


def evidence_reason(winner,judgments,evidence,context=None,*,recent=()):
    """Use current observations or explicitly attributed model measurements.

    A naturalness predictor is not a diagnosis of pace, emotion or pronunciation.
    Fail closed when the selected side has no corresponding current evidence.
    """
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
    observed=comparisons(winner,evidence or {},context)
    if observed:return observed[0]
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
    normalized=lambda text:re.sub(r'\b[AB]\b','clip',text).lower()
    return min(ordered,key=lambda text:max((SequenceMatcher(None,normalized(text),normalized(old)).ratio()
                                           for old in recent),default=0))
