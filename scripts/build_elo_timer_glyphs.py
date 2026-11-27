"""Build exact glyph variants from visually checked archived timer labels."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
from player_clock_templates import glyphs,labeled_parts,digit_pair_parts

ROOT=Path(__file__).resolve().parents[1]
SOURCES=[
    ('tests/fixtures/nov24_b_terminal_28.png',(1052,549,1130,566),'0:28/0:28'),
    ('tests/fixtures/nov24_b_origin_28.png',(1052,549,1130,566),'0:00/0:28'),
    ('tests/fixtures/nov24_b_terminal_28.png',(415,549,490,566),'0:27/0:27'),
]
def build():
    profiles=[]
    for threshold in (220,230):
        atlas={}
        for source,box,text in SOURCES:
            parts=glyphs(cv2.imread(str(ROOT/source)),box,threshold)
            labels=labeled_parts(parts,text)
            if labels is None:continue
            for label,tile in zip(labels,parts):
                for key,variant in [(label,tile)]+digit_pair_parts(label,tile):
                    value=variant.astype('uint8').tolist()
                    if value not in atlas.setdefault(key,[]):atlas[key].append(value)
        profiles.append({'threshold':threshold,'atlas':atlas})
    (ROOT/'assets/elo_timer_glyphs.json').write_text(json.dumps(
        {'version':1,'sources':[{'file':s,'box':b,'verified_text':t} for s,b,t in SOURCES],
         'profiles':profiles}),encoding='utf-8')
if __name__=='__main__':build()
