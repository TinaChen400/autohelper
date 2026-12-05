"""Content-based navigation for overall+rationale pages, independent of IDs/pixels."""
import re

def action(lines,default=False):
    text=re.sub('[^a-z]','',' '.join(t.lower() for _,t,s in lines if s>=.6))
    if 'overallpreference' in text and 'rationale' in text and 'cannotevaluatethispair' in text:return 'read'
    return 'down' if should_scroll_down(lines,default=default) else 'up'

def should_scroll_down(lines,default=False):
    text=re.sub('[^a-z]','',' '.join(t.lower() for _,t,s in lines if s>=.6))
    rating='overallpreference' in text
    rationale='rationale' in text or 'brieflyexplain' in text
    footer='cannotevaluatethispair' in text
    players='conversationa' in text or 'conversationb' in text
    # A sticky Submit alone does not establish that the lower form is visible.
    if not footer and (rating or rationale or players):return True
    # At the bottom with the actual row above the viewport, go upward.
    if footer and not rating:return False
    return default
