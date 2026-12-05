"""Reusable normalized hints plus actual OCR anchors; no guessed clicks."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def read_view(flow):
    from conversation_auto import player_rows
    from conversation_ocr import refine_timer_lines
    image=flow.grab(flow.hwnd)[0];h,w=image.shape[:2]
    config=json.loads((ROOT/'assets/task_type_snapshots/overall_v2_layout_anchors.json').read_text(encoding='utf-8'))
    a,b,c,d=config['ocr_search_roi'];left,top,right,bottom=int(w*a),int(h*b),int(w*c),int(h*d)
    local=flow.detector.ui_lines(image[top:bottom,left:right],max_aspect=120)
    lines=[(np.asarray(q)+[left,top],text,score) for q,text,score in local]
    # In an unusual browser/window geometry, widen rather than imprison the
    # recognizer inside its registered approximate ratios.
    from rating_reader import question_marker
    if not lines or (not player_rows(lines,image) and not question_marker(lines)):
        lines=flow.detector.ui_lines(image,max_aspect=120)
    lines=refine_timer_lines(flow.detector,image,lines)
    players=player_rows(lines,image)
    from player_pixel_cache import remember
    from player_clock_templates import teach
    for player in players.values():
        remember(flow,image,player);teach(flow,image,player,lines)
    if players:flow.player_layout_identity=tuple(flow.identity or ())
    return image,lines,players

def observed_anchors(image,lines,players):
    from rating_reader import dimension_key,is_overall_rationale_heading
    h,w=image.shape[:2];anchors={};dimensions=set()
    for q,text,score in lines:
        if score<.6:continue
        key=dimension_key(text)
        if key:dimensions.add(key)
        normalized=''.join(c for c in text.lower() if c.isalpha())
        name=('start' if normalized=='startlistening' else 'submit' if normalized in ('submit','submitratings')
              else 'rationale' if is_overall_rationale_heading(text) else key)
        if name:
            q=np.asarray(q);x,y=q.min(axis=0);r,b=q.max(axis=0)
            anchors.setdefault(name,[]).append({'text':text,'score':float(score),
                'box':[float(x),float(y),float(r-x),float(b-y)],
                'normalized_box':[float(x/w),float(y/h),float((r-x)/w),float((b-y)/h)]})
    for name,p in players.items():
        anchors['player_'+name]={'header':p['header'],'button':p['button'],'timer':p['timer'],'control':p['control']}
    return anchors,sorted(dimensions)
