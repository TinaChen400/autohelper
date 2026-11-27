"""Everyday wording for existing audio observations; never create new traits."""
import re

VOICE_PROMPT = (
    'Write like a person leaving a quick comment about a conversation. '
    'Use very simple everyday English, one or two short sentences. '
    'Avoid delivery, constant, consistently, based on, and stock better than sentences. '
    'Say what A and B actually do using supported pace, pauses, tone or naturalness. '
    'For example structures only: A ... while B ...; B ... . A ...; '
    'The pauses ... in A, but ... in B. These are structures, not audio evidence. '
    'Do not always start with I prefer, A has, or A sounds better because. '
    'Vary the opening, clause order and sentence length using recent comments as hints. '
    'Do not add a new sound, problem or advantage just to make the wording different. '
    'Use doubtful instead of incredulous. Do not use exasperation, self-deprecating or formal analysis terms. '
)


def plain_words(text):
    """Replace jargon without changing the observation or A/B labels."""
    if not isinstance(text,str):return text
    # Typography is not an audible observation. Normalize only equivalent
    # punctuation; never drop arbitrary Unicode or alter a word/negation.
    text=text.translate(str.maketrans({'\u2019':"'",'\u2018':"'",'\u201c':'"','\u201d':'"',
        '\u00a0':' ','\u2013':' - ','\u2014':' - '}))
    for pattern,replacement in (
        (r'\bdelivery\b','speech'),
        (r'\bconstant\b','steady'),
        (r'\bconsistently\b','throughout'),
        (r'\bincredulous\b','doubtful'),
    ):
        text=re.sub(pattern,replacement,text,flags=re.I)
    return text
