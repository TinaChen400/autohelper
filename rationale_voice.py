"""Everyday wording for existing audio observations; never create new traits."""
import re

VOICE_PROMPT = (
    'Write like a person leaving a quick comment about a conversation. '
    'Use very simple everyday English, one or two short sentences. '
    'Avoid delivery, constant, consistently, based on, and stock better than sentences. '
    'Say what A and B actually do using supported pace, pauses, tone or naturalness. '
    'For example structures only: A ... while B ...; B ... . A ...; '
    'The pauses ... in A, but ... in B. These are structures, not audio evidence. '
    'User style examples only, never facts about the current audio: B has better pausing, stress and flow. '
    'I prefer B. It sounds fuller, with better pacing. Do not copy these sentences. '
    'Another style example only: A has the right tone. B sounds exaggerated and drawn out. '
    'Use this plain style only for traits supported by the current listening notes. '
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
    # Equivalent adjective-to-phrase rewrite; retain negation and qualifiers.
    text=re.sub(r'\b(the|a|its) confrontational (tone|style)\b',
                lambda m:m.group(1)+' '+m.group(2)+' of an argument',text,flags=re.I)
    # Name the same pitch observation in ordinary words. Handle quantity
    # before the bare noun so "little/no" never turns into a positive claim.
    text=re.sub(r'\b(little|no|much|less|more|enough|slight) pitch variation\b',lambda m:m.group(1)+' change in pitch',text,flags=re.I)
    text=re.sub(r'\bpitch variation\b','changes in pitch',text,flags=re.I)
    for pattern,replacement in (
        (r'\bdelivery\b','speech'),
        (r'\bconstant\b','steady'),
        (r'\bconsistently\b','throughout'),
        (r'\bincredulous\b','doubtful'),
    ):
        text=re.sub(pattern,replacement,text,flags=re.I)
    return text
