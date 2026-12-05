"""Content-based navigation for overall+rationale pages, independent of IDs/pixels."""
import re
from v2_policy import phrase_match

def anchors(lines):
    text=' '.join(t for _,t,s in lines if s>=.6)
    return {name:any(phrase_match(text,label)>=.8 for label in labels) for name,labels in
            {'rating':('overall preference',),'rationale':('rationale','briefly explain'),
             'footer':('cannot evaluate this pair',),'players':('conversation A','conversation B')}.items()}

def action(lines,default=False):
    seen=anchors(lines)
    if seen['rating'] and seen['rationale'] and seen['footer']:return 'read'
    # No reliable footer means there is no evidence we overscrolled. Search
    # downward in this registered task instead of repeatedly scrolling at top.
    if not any(seen.values()):return 'down'
    return 'down' if should_scroll_down(lines,default=default) else 'up'

def should_scroll_down(lines,default=False):
    seen=anchors(lines)
    rating,rationale,footer,players=(seen[name] for name in ('rating','rationale','footer','players'))
    # A sticky Submit alone does not establish that the lower form is visible.
    if not footer and (rating or rationale or players):return True
    # At the bottom with the actual row above the viewport, go upward.
    if footer and not rating:return False
    return default
