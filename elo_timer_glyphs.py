"""Exact pixel timer fallback for the small remote Elo font, never a prediction."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

@lru_cache(maxsize=1)
def profiles():
    data=json.loads((Path(__file__).resolve().parent/'assets/elo_timer_glyphs.json').read_text())
    return [(p['threshold'],{c:[np.asarray(t,dtype=bool) for t in tiles]
                            for c,tiles in p['atlas'].items()}) for p in data['profiles']]

def read(image,button):
    from player_clock_templates import glyphs,decode_tile
    from playback import parse_timer
    x,y,w,h=button
    box=(max(0,round(x+w*2)),max(0,y+round(h*.18)),
         min(image.shape[1],round(x+w*5.3)),min(image.shape[0],y+round(h*.85)))
    votes=[]
    for threshold,atlas in profiles():
        parts=glyphs(image,box,threshold)
        decoded=[decode_tile(tile,atlas) for tile in parts]
        if not decoded or any(t is None for t in decoded):continue
        value=parse_timer(''.join(decoded))
        if value:votes.append(value)
    return votes[0] if len(votes)>=2 and len(set(votes))==1 else None
