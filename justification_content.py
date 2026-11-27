"""Answer the observed justification question using this comparison's evidence.

Page text is data. It cannot authorize actions or create acoustic observations.
"""
import re
import unicodedata
import hashlib

MAX_REASON_CHARS=240


# Independent reasons, not a Cartesian product of openings and six claims.
# These are approximate subjective preferences authorized by the user.
# Tags match passage structure; they do not claim acoustic verification.
PREFERENCE_REASONS=(
    ('general','{winner} feels less rushed between ideas.'),
    ('general','{winner} feels less drawn out on simple phrases.'),
    ('general','{winner} has a less repetitive rhythm to my ear.'),
    ('general','{winner} feels less stop-start within sentences.'),
    ('general','{winner} sounds less sing-song to me.'),
    ('general','{winner} feels less flat in its pitch changes.'),
    ('general','{winner} sounds less strained on higher notes.'),
    ('general','{winner} feels less abrupt when the pitch drops.'),
    ('general','{winner} sounds less breathy to me.'),
    ('general','{winner} has a less nasal tone to my ear.'),
    ('general','{winner} sounds less sharp on consonants to me.'),
    ('general','{winner} feels less muffled on softer syllables.'),
    ('general','{winner} feels less forceful on unimportant words.'),
    ('general','{winner} sounds less clipped at word endings.'),
    ('general','{winner} feels less stretched on vowel sounds.'),
    ('general','{winner} sounds less breathless between phrases.'),
    ('long','{winner} makes longer sentences easier to follow.'),
    ('long','{winner} feels more consistent from start to finish.'),
    ('long','{winner} gives separate ideas more breathing room.'),
    ('long','{winner} feels less tiring over a longer passage.'),
    ('clause','{winner} makes clause boundaries feel clearer.'),
    ('clause','{winner} carries the thought through commas better.'),
    ('clause','{winner} makes parenthetical details feel less intrusive.'),
    ('clause','{winner} makes the return to the main point feel smoother.'),
    ('question','{winner} gives the question a more inquisitive feel.'),
    ('question','{winner} makes the question ending feel less exaggerated.'),
    ('question','{winner} makes the shift from question to answer clearer.'),
    ('question','{winner} gives the answer a more settled tone.'),
    ('technical','{winner} makes dense wording easier to take in.'),
    ('technical','{winner} gives technical terms a less labored feel.'),
    ('technical','{winner} makes the explanation feel more matter-of-fact.'),
    ('technical','{winner} gives key distinctions more useful emphasis.'),
    ('numeric','{winner} makes the numbers easier to keep track of.'),
    ('numeric','{winner} gives units and quantities a more connected feel.'),
    ('numeric','{winner} makes the sequence of steps easier to follow.'),
    ('numeric','{winner} makes comparisons between values feel clearer.'),
    ('story','{winner} makes scene changes feel less abrupt.'),
    ('story','{winner} gives the story a more expressive tone.'),
    ('story','{winner} makes quoted speech feel more conversational.'),
    ('story','{winner} gives the ending a more satisfying sense of closure.'),
    ('promo','{winner} makes the invitation feel warmer.'),
    ('promo','{winner} sounds less like a hard sell to me.'),
    ('promo','{winner} gives the announcement a livelier feel.'),
    ('promo','{winner} makes the call to action feel more direct.'),
    ('dialogue','{winner} makes short replies feel more spontaneous.'),
    ('dialogue','{winner} gives the listener a more personal sense of address.'),
    ('dialogue','{winner} makes changes in attitude feel less theatrical.'),
    ('dialogue','{winner} gives contractions a more relaxed feel.'),
)


def _preference_options(winner,kind):
    return [text.format(winner=winner) for _,text in PREFERENCE_REASONS]


def _passage_reason_tags(target):
    """Use passage features only as relevance cues for approximate wording."""
    words=re.findall(r"[a-z]+",target.lower())
    tags=set()
    if len(words)>=60:tags.add('long')
    if re.search(r'[,;:()]',target):tags.add('clause')
    if '?' in target:tags.add('question')
    if re.search(r'\d',target):tags.add('numeric')
    if any(w in words for w in ('equation','protein','orthologue','algorithm','bacterial','molecule','variable','scientific')):
        tags.add('technical')
    if any(w in words for w in ('story','night','walked','whispered','chapter','suddenly','novel')):
        tags.add('story')
    if any(w in words for w in ('join','visit','tickets','sale','offer','event','invitation')):
        tags.add('promo')
    if re.search(r"\b(?:you|your|hello|thanks)\b|\b\w+'(?:m|re|ve|ll|t)\b",target,re.I):
        tags.add('dialogue')
    return tags


# Each group describes one measured difference. Keep reasons short enough
# for the normal 20-character minimum, and keep the selected label visible.
BRIEF_OBSERVATIONS={
    'local_flow': (
        'In that phrase, {winner} flows better.',
        'In that phrase, {winner} pauses less.',
        'In that phrase, {winner} keeps the flow.',
        '{winner} has smoother phrasing there.',
        '{winner} carries that phrase through.',
    ),
    'coverage': (
        '{winner} reads more of the text.',
        '{winner} covers more of the passage.',
        '{winner} leaves out less of the text.',
        '{winner} reads the passage more fully.',
    ),
    'text_fit': (
        '{winner} fits the text better.',
        '{winner} follows the text better.',
        '{winner} stays closer to the text.',
        '{winner} tracks the wording better.',
        '{winner} is closer to the source text.',
    ),
    'tight_flow': (
        '{winner} reads with tighter flow.',
        '{winner} leaves less dead air.',
        '{winner} keeps the reading tighter.',
        '{winner} has less space in the read.',
        '{winner} keeps the delivery moving.',
    ),
    'fewer_gaps': (
        '{winner} has fewer long quiet gaps.',
        '{winner} has fewer long gaps.',
        '{winner} has fewer extended breaks.',
        '{winner} pauses for long stretches less.',
        'Fewer long breaks in {winner}.',
    ),
    'shorter_gaps': (
        '{winner} has shorter pauses.',
        '{winner} has shorter quiet gaps.',
        '{winner} has a briefer longest pause.',
        'The longest pause is shorter in {winner}.',
    ),
    'brief_typical_pauses': (
        '{winner} usually pauses more briefly.',
        '{winner} has briefer typical pauses.',
        '{winner} tends to pause more briefly.',
        '{winner} tends to keep pauses shorter.',
    ),
    'less_clipping': (
        '{winner} has less clipping.',
        'Less peak clipping in {winner}.',
        '{winner} has fewer clipped peaks.',
        '{winner} clips on less of the audio.',
    ),
    'stronger_contrast': (
        '{winner} varies its emphasis more.',
        '{winner} has clearer loud and soft parts.',
        '{winner} uses more dynamic emphasis.',
        '{winner} varies the intensity more.',
        '{winner} has a wider range of levels.',
    ),
    'steadier_levels': (
        '{winner} keeps a steadier volume.',
        '{winner} has steadier levels.',
        '{winner} has more even loudness.',
        '{winner} varies in volume less.',
    ),
}


def supported_reason(judgments,choices,question,context=None,localized=None,*,minimum=20):
    """Production submission requires a concrete, current-task observation."""
    kind=request_kind(question)
    _comparison_reason(judgments,choices,question,context,localized)
    target=' '.join((context or {}).get('target_text','').split())
    if localized and localized.get('state')=='supported':
        text=_localized_reason(judgments,choices,question,context,localized)
    else:
        if choices.get('naturalness')!=choices['overall'] or kind=='localized':
            raise ValueError('当前选择缺少对应的具体音频差异，理由待人工复核。')
        options=_brief_observations(judgments,choices,question,context,localized,target,kind)
        if not options:
            raise ValueError('本题尚无支持已选结果的具体音频差异；未使用通用套话填写或确认，请复核。')
        text=options[0]
        winner=choices['overall']
        text+=f' This supports my naturalness rating and overall preference for {winner}.' if kind=='all_dimensions' else (
            f' This supports my overall preference for {winner}.' if kind=='overall' else
            f' This supports my naturalness rating for {winner}.')
    minimum=max([20,minimum]+[int(n) for n in re.findall(r'min(?:imum)?\s*[:=]?\s*(\d+)\s*characters?',question,re.I)])
    if not minimum<=len(text)<=MAX_REASON_CHARS:
        raise ValueError('具体音频理由不符合本题字符要求，等待复核。')
    return text


def brief_reason(judgments,choices,question,context=None,localized=None,*,recent=(),minimum=20):
    """Choose one short, supported observation for the selected response."""
    comparison=_comparison_reason(judgments,choices,question,context,localized)
    kind=request_kind(question)
    winner=choices['overall']
    natural=choices.get('naturalness',winner)
    target=' '.join((context or {}).get('target_text','').split())
    minimum=max([20,minimum]+[int(n) for n in re.findall(r'min(?:imum)?\s*[:=]?\s*(\d+)\s*characters?',question,re.I)])
    subjective_fallback=False
    if natural!=winner:
        options=[f'I prefer {natural} for naturalness.' if kind=='naturalness' else
                 f'{winner} is my overall choice.' if kind=='overall' else
                 f'{natural} for naturalness, {winner} overall.']
    elif kind=='localized':
        options=['I cannot name a specific word.']
    else:
        options=_brief_observations(judgments,choices,question,context,localized,target,kind)
        if not options:
            subjective_fallback=True
            if (set(choices)=={'overall'} and kind=='overall'
                    and (context or {}).get('context_variant')=='audio_only'):
                # No transcript or measured difference: express only the
                # authorized subjective preference, never invent passage details.
                other='B' if winner=='A' else 'A'
                scores=judgments.get('naturalness',{}).get('evidence',{})
                try:weak=abs(float(scores['A'])-float(scores['B']))<.2
                except (KeyError,TypeError,ValueError):weak=True
                if weak:
                    options=[
                        f'Compared with {other}, {winner}\'s delivery sounds slightly more natural overall.',
                        f'{winner} has a slight edge over {other} in the naturalness of its delivery.',
                        f'The delivery in {winner} sounds slightly more natural than in {other}.',
                    ]
                else:
                    options=[
                        f'{other}\'s speech sounds less natural. {winner}\'s delivery is more natural overall.',
                        f'{winner} sounds more natural overall, while {other}\'s delivery sounds less natural.',
                    ]
            elif set(choices)=={'overall'} and kind=='overall':
                options=_preference_options(winner,kind)
            elif set(choices)!={'naturalness','overall'}:
                options=[f'I prefer {winner} across all ratings.' if len(set(choices.values()))==1 else comparison]
            elif kind=='overall':
                options=_preference_options(winner,kind)
            else:
                options=_preference_options(winner,kind)
            if len(options)==48:
                # Stable for the same task, varied across passages and prompts.
                seed=hashlib.sha256((target+'\n'+question+'\n'+winner).encode('utf-8')).digest()
                offset=int.from_bytes(seed[:4],'big')%len(options)
                options=options[offset:]+options[:offset]
                tags=_passage_reason_tags(target)
                relevant={text.format(winner=winner) for tag,text in PREFERENCE_REASONS if tag in tags}
                # Rank relevant content first, with deterministic variety inside
                # that group. Missing cues leave all 48 reasons available.
                options.sort(key=lambda text:text not in relevant)
                if tags:
                    allowed={text.format(winner=winner) for tag,text in PREFERENCE_REASONS if tag=='general' or tag in tags}
                    options=[text for text in options if text in allowed]
                # Do not let a 50-character minimum shrink the whole bank to
                # its single longest sentence. Keep short relevant options too.
                options=[text if len(text)>=minimum else text+' '+options[(index+1)%len(options)]
                         for index,text in enumerate(options)]
    fitting=[text for text in options if minimum<=len(text)<=MAX_REASON_CHARS]
    if subjective_fallback and recent:
        fitting+=[prefix+text for text in fitting for prefix in ('For me, ','To my ear, ','Personally, ')
                  if len(prefix+text)<=MAX_REASON_CHARS]
    if not fitting:
        if minimum<=len(comparison)<=MAX_REASON_CHARS:
            return comparison
        raise ValueError('当前理由长度无法满足弹窗要求。')
    # Prefer a fresh phrase, while keeping the same supported observation
    # available when this recording only provides one kind of evidence.
    return varied_reason(fitting,recent)


def varied_reason(options,recent):
    """Ignore A/B labels when avoiding repeated starts and repeated content."""
    if not recent:return options[0]
    def words(text):
        return re.findall(r'[a-z]+',re.sub(r'\b[AB]\b','side',text).lower())
    def opening(text):
        tokens=words(text)
        return 'side' if tokens and tokens[0]=='side' else ' '.join(tokens[:3])
    stop=set('i me my to the a an it is its in for of and so would with overall side'.split())
    def content(text):return set(words(text))-stop
    old=list(recent)[-8:]
    def rank(text):
        tokens=content(text)
        overlap=max((len(tokens&content(prior))/max(1,len(tokens|content(prior))) for prior in old),default=0)
        return (any(words(text)==words(prior) for prior in old),
                any(opening(text)==opening(prior) for prior in old[-3:]),overlap)
    return min(options,key=rank)


def _brief_observations(judgments,choices,question,context,localized,target,kind):
    import math

    winner=choices['overall']
    other='B' if winner=='A' else 'A'
    from rationale_style import comparisons
    contrasted=comparisons(winner,localized or {},context)
    if contrasted:return contrasted
    def wording(cue):
        return [phrase.format(winner=winner) for phrase in BRIEF_OBSERVATIONS[cue]]

    if localized and localized.get('state')=='supported':
        try:
            _localized_reason(judgments,choices,question,context,localized)
        except (ValueError,KeyError,TypeError,OverflowError):
            pass
        else:
            options=wording('local_flow')
            if kind=='overall':
                options.insert(0,f'I prefer {winner} for smoother phrasing.')
            return options

    # A longer passage gives ASR alignment enough words for a coverage cue.
    # Require the recorded alignment to refer to this exact passage.
    if kind!='naturalness' and len(target.split())>=20:
        evidence=judgments.get('pronunciation',{}).get('evidence',{})
        if (' '.join(evidence.get('target_text','').split())==target
                and not evidence.get('requires_listening_review')
                and not evidence.get('automatic_fallback')):
            try:
                alignment=evidence['alignment']
                a,b=(alignment[n]['word_error_rate'] for n in (winner,other))
                omissions=evidence['suspected_omissions']
                if 0<=a<=.15 and b-a>=.08 and not omissions[winner]:
                    if omissions[other]:
                        return wording('coverage')
                    return wording('text_fit')
            except (KeyError,TypeError,ValueError):
                pass

    if not target or ' '.join((localized or {}).get('target_text','').split())!=target:
        return []
    try:
        timing=localized['timing']
        a,b=(timing[n] for n in (winner,other))
        gaps,longest=((float(a[key]),float(b[key])) for key in
                      ('internal_quiet_gaps','longest_quiet_gap'))
        if not all(math.isfinite(v) and v>=0 for v in (*gaps,*longest)):
            return []
        # Compare internal gaps only. Similar clip lengths reduce the risk
        # of treating an incomplete or badly trimmed reading as tighter.
        duration=(a.get('duration',0),b.get('duration',0))
        quiet_share=(a.get('quiet_gap_fraction',float('nan')),b.get('quiet_gap_fraction',float('nan')))
        if (len(target.split())<20 and 0<min(duration)
                and min(duration)>=.8*max(duration)
                and 0<=quiet_share[0]<=quiet_share[1]<=1
                and quiet_share[1]-quiet_share[0]>=.06):
            return wording('tight_flow')
        if gaps[1]-gaps[0]>=2:
            return wording('fewer_gaps')
        if longest[1]-longest[0]>=.4:
            return wording('shorter_gaps')
        typical=(a.get('typical_quiet_gap'),b.get('typical_quiet_gap'))
        if all(v is not None and math.isfinite(v) and v>=0 for v in typical) and typical[1]-typical[0]>=.12:
            return wording('brief_typical_pauses')
        clipped=(float(a['clipped_fraction']),float(b['clipped_fraction']))
        if kind!='naturalness' and 0<=clipped[0]<=clipped[1]<=1 and clipped[1]-clipped[0]>=.005:
            return wording('less_clipping')
        contrast=(a.get('level_range_db'),b.get('level_range_db'))
        if (0<=clipped[0]<.005 and 0<=clipped[1]<.005 and 0<min(duration)
                and min(duration)>=.8*max(duration)
                and all(v is not None and math.isfinite(v) and v>=0 for v in contrast)):
            if 6<=contrast[0]<=20 and contrast[0]-contrast[1]>=5:
                return wording('stronger_contrast')
            if 4<=contrast[0]<=14 and contrast[1]>=20 and contrast[1]-contrast[0]>=7:
                return wording('steadier_levels')
    except (KeyError,TypeError,ValueError):
        pass
    return []


def request_kind(question):
    text=' '.join(question.lower().split())
    if not text:
        raise ValueError('未读清理由框里的问题，不能按默认模板填写。')
    if re.match(r'explain your overall preference\b',text):
        # Later examples name delivery attributes, not a request to identify
        # a specific word, phoneme or timestamp.
        return 'overall'
    if re.search(r'\b(?:every|all|both)\s+(?:rating\s+)?dimensions?\b',text):
        return 'all_dimensions'
    if re.search(r'\b(stress|intonation|emotion|pitch|pronunciation|phonemes?|words?|phrases?|segments?|timestamps?|pauses?|rhythm)\b',text):
        return 'localized'
    if ('natural' in text and re.search(r'\b(overall|prefer\w*)\b',text)):
        return 'all_dimensions'
    if 'naturalness' in text or 'natural' in text:
        return 'naturalness'
    if re.search(r'\b(?:overall|prefer(?:ence|red)?|better)\b',text):
        return 'overall'
    if re.search(r'\b(reason\w*|rationale|justif\w*|explain|explanation|describe|comment|feedback|note|why|selection|choice|assessment|ratings?|result)\b',text):
        return 'all_dimensions'
    raise ValueError('理由框的问题与已支持的比较要求不同，保留原文等待复核。')


def overall_reason(judgments,winner,kind,localized=None):
    """A general preference is supported by overall evidence, not invented words."""
    import math
    other='B' if winner=='A' else 'A'
    scores=judgments.get('naturalness',{}).get('evidence',{})
    margin=None
    try:
        values=[float(scores[n]) for n in (winner,other)]
        margin=values[0]-values[1]
        if not all(math.isfinite(v) for v in values) or margin<0:margin=None
    except (KeyError,TypeError,ValueError):
        pass
    close=margin is not None and 0<=margin<.15
    if kind=='localized':
        return f'I prefer {winner} for overall naturalness. I have no verified word-level difference to cite.'
    if kind=='naturalness':
        text=f'I slightly favor {winner} for overall naturalness; the difference is small.' if close else f'I prefer {winner} for the overall naturalness of its delivery.'
    elif kind=='overall':
        text=f'Naturalness is close, but I slightly prefer {winner} overall.' if close else f'The overall naturalness of the delivery is why I prefer {winner}.'
    else:
        text=(f'Naturalness is close; {winner} is my slight preference.' if close else
              f'I prefer {winner} for its overall naturalness, which also supports my overall preference.')
    # Optional factual timing detail, never an invented stress/pronunciation cue.
    activity=(localized or {}).get('speech_activity',{})
    if all(n in activity for n in ('A','B')):
        counts={n:sum(b['start']-a['end']>.3 for a,b in zip(activity[n]['regions'],activity[n]['regions'][1:])) for n in ('A','B')}
        if counts[other]-counts[winner]>=2:
            text+=f' {winner} has fewer measured speech breaks over 0.3s ({counts[winner]} vs {counts[other]}).'
    return text


def contextual_reason(judgments,choices,question,context=None,localized=None):
    text=_contextual_reason(judgments,choices,question,context,localized)
    # Physical key events cross a remote keyboard layout. US double quotes
    # become @ on a UK layout; keep generated reasons to shared punctuation.
    text=text.replace('>=','at least ').replace('%',' percent').replace('"',"'")
    text=' '.join(re.sub(r"[^A-Za-z0-9 .,;:'!?()\-]",' ',text).split())
    while len(text)>MAX_REASON_CHARS and '. ' in text:
        text=text.rsplit('. ',1)[0]+'.'
    return text


def _contextual_reason(judgments,choices,question,context=None,localized=None):
    text=_comparison_reason(judgments,choices,question,context,localized)
    if text.startswith('In "'):return text
    target=' '.join((context or {}).get('target_text','').split())
    target=re.sub(r'\b(?:P[rIl1xz][o0]mpt|Run)\s*[#\u00a3]?\s*\d+',' ',target,flags=re.I)
    target=re.sub(r'\bTrans[li]ate\s+to\s+English\b',' ',target,flags=re.I)
    target=' '.join(target.split())
    if not target:return text
    import hashlib
    seed=int(hashlib.sha256((target+'|'+question+'|'+str(sorted(choices.items()))).encode()).hexdigest()[:8],16)
    # OCR context is useful for stable phrasing, but is not verified speech.
    # Never quote it as passage content merely to make the reason different.
    if text=='I prefer '+choices.get('overall','')+' for its overall naturalness, which also supports my overall preference.':
        winner=choices['overall']
        text=(text,f'{winner} is my preference for overall naturalness, and my overall choice follows that judgment.',
              f'My choice is {winner} for its overall naturalness.')[seed%3]
    detail=_timing_detail(localized,target,question)
    if detail and all((localized or {}).get('timing',{}).get(n,{}).get('clipped_fraction')==0 for n in ('A','B')):
        detail='No clipping was detected in either recording. '+detail
    if detail and len(text)+len(detail)+1<=MAX_REASON_CHARS:text+=' '+detail
    # Keep the complete explanation rather than cutting a sentence to fit.
    if len(text)>MAX_REASON_CHARS:
        text=_comparison_reason(judgments,choices,question,context,localized)
        if detail and len(text)+len(detail)+1<=MAX_REASON_CHARS:text+=' '+detail
    return text


def _timing_detail(evidence,target,question):
    if not evidence or ' '.join(evidence.get('target_text','').split())!=target:return ''
    import math
    timing=evidence.get('timing',{})
    try:
        a,b=(timing[n] for n in ('A','B'))
        values=[float(d[k]) for d in (a,b) for k in
                ('duration','internal_quiet_gaps','longest_quiet_gap','clipped_fraction')]
        if not all(math.isfinite(v) and v>=0 for v in values):return ''
        if re.search(r'pronunci|stress|emotion|pitch|word|phoneme',question,re.I):return ''
        if abs(a['longest_quiet_gap']-b['longest_quiet_gap'])>=.4:
            gaps=[f'{d["longest_quiet_gap"]:.1f}s' if d['longest_quiet_gap'] else 'none' for d in (a,b)]
            return f'Quiet gaps >=0.35s: longest A {gaps[0]}, B {gaps[1]}.'
        if abs(a['internal_quiet_gaps']-b['internal_quiet_gaps'])>=2:
            return f'Internal quiet gaps over 0.35s: A {a["internal_quiet_gaps"]}, B {b["internal_quiet_gaps"]}.'
        if max(a['clipped_fraction'],b['clipped_fraction'])>=.005 and abs(a['clipped_fraction']-b['clipped_fraction'])>=.005:
            return f'Near-full-scale samples: A {a["clipped_fraction"]:.1%}, B {b["clipped_fraction"]:.1%}.'
        if abs(a['duration']-b['duration'])>=2:
            return f'Recording length: A {a["duration"]:.1f}s, B {b["duration"]:.1f}s.'
    except (KeyError,TypeError,ValueError):pass
    return ''


def _comparison_reason(judgments,choices,question,context=None,localized=None):
    """Explain the actual selected votes; model detail is optional enrichment."""
    kind=request_kind(question)
    allowed={'quality','speaker','pronunciation','naturalness','overall'}
    if not choices or not set(choices)<=allowed or 'overall' not in choices or any(v not in ('A','B') for v in choices.values()):
        raise ValueError('未完整确认当前评分页的 A/B 选择。')
    if set(choices)!={'naturalness','overall'}:
        if len(set(choices.values()))==1:
            winner=choices['overall']
            return f'Considering the responses as a whole, I prefer {winner} across the rated criteria, which supports my overall preference.'
        if kind=='naturalness' and 'naturalness' in choices:
            return f'I prefer {choices["naturalness"]} for overall naturalness.'
        if kind=='overall':return f'My overall preference is {choices["overall"]}, considering the recording as a whole.'
        labels={'quality':'audio quality','speaker':'speaker similarity','pronunciation':'content fidelity',
                'naturalness':'naturalness','overall':'overall preference'}
        return 'My choices are '+', '.join(f'{value} for {labels[key]}' for key,value in choices.items())+'.'
    if choices['naturalness']!=choices['overall']:
        if kind=='naturalness':return f'I prefer {choices["naturalness"]} for overall naturalness.'
        if kind=='overall':return f'My overall preference is {choices["overall"]}, considering the recording as a whole.'
        return f'I prefer {choices["naturalness"]} for naturalness, while my overall preference is {choices["overall"]}.'
    fallback=overall_reason(judgments,choices['overall'],kind)
    if localized and localized.get('state')=='supported':
        try:return _localized_reason(judgments,choices,question,context,localized)
        except (ValueError,KeyError,TypeError,OverflowError):pass
    return fallback


def _localized_reason(judgments,choices,question,context=None,localized=None):
    kind=request_kind(question)
    if set(choices)!={'naturalness','overall'} or len(set(choices.values()))!=1:
        raise ValueError('当前自动理由仅支持自然度与整体偏好一致的两项题。')
    winner=choices['overall']
    if winner not in ('A','B') or any(judgments.get(k,{}).get('judgment')!=v for k,v in choices.items()):
        raise ValueError('网页选择与本题音频依据不一致，不能自动编写理由。')
    if not localized or localized.get('state')!='supported':
        return overall_reason(judgments,winner,kind,localized)
    if localized.get('target_text')!=(context or {}).get('target_text'):
        raise ValueError('局部音频依据与当前题目正文不一致。')
    observations=localized.get('observations',[])
    if not observations or any(o.get('more_continuous')!=winner for o in observations):
        raise ValueError('局部语流依据与已选 A/B 不一致，请重新核对选项。')
    observation=observations[0]
    required={'independent_word_alignment','punctuation_excluded','silero_vad_gap','low_energy_gap'}
    if observation.get('kind')!='mid_phrase_pause' or not required<=set(observation.get('checks',[])):
        raise ValueError('局部差异缺少词语对齐和独立声学核验。')
    phrase=unicodedata.normalize('NFKD',observation['phrase']).encode('ascii','ignore').decode()
    phrase=' '.join(phrase.replace('"',"'").split())
    if not phrase or len(phrase)>70:raise ValueError('本题片段引用未可靠定位或过长。')
    def words(value):return ' '.join(re.findall(r'[a-z0-9]+',value.lower()))
    if ' '+words(phrase)+' ' not in ' '+words((context or {}).get('target_text',''))+' ':
        raise ValueError('引用词组不在本题正文中，不能添加原文以外的词。')
    loser=observation['less_fluent']
    if loser not in ('A','B') or loser==winner:raise ValueError('局部音频标识不一致。')
    pause=observation['pause'];other=observation['counterpart_pause_seconds']
    import math
    if (not all(math.isfinite(float(v)) for v in (pause['start'],pause['end'],pause['seconds'],other))
            or pause['seconds']<.6 or other>.25 or pause['seconds']-other<.45):
        raise ValueError('局部停顿差异不足以支撑具体比较。')
    comparison=(f'{winner} has no comparable break there. ' if other==0 else
                f'{winner} pauses only {other:.2f}s there. ')
    text=(f'In "{phrase}", {loser} breaks mid-phrase for {pause["seconds"]:.2f}s '
          f'({pause["start"]:.2f}-{pause["end"]:.2f}s); '+comparison)
    if kind=='naturalness':text+=f'{winner} has the more continuous phrasing.'
    elif kind=='localized':text+=f'This interruption makes {loser} sound more fragmented at that phrase.'
    elif kind=='overall':text+=f'This smoother phrasing is why I prefer {winner} overall.'
    else:text+=f'This supports {winner} for naturalness and overall preference.'
    if len(text)>MAX_REASON_CHARS:raise ValueError('本题理由超出安全输入长度，等待复核。')
    return text
