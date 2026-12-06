"""Fresh GPU-OCR validation for codec-changing idle Start controls."""
import numpy as np
from rating_reader import question_marker
from v2_policy import phrase_match

def validate(flow,fresh,box,player,identity_scope=None):
    from conversation_auto import player_rows
    def reject(reason,**fields):
        flow.log('start_gate_rejected',reason=reason,**fields)
        return False
    reference=getattr(flow,'v2_fast_identity_reference',None)
    unchanged=False
    if reference and dict(reference['identity'])==dict(flow.identity) and reference['shape']==fresh.shape:
        x,y,r,b=reference['box'];unchanged=np.array_equal(reference['pixels'],fresh[y:b,x:r])
    if unchanged:
        marker=tuple(flow.identity);flow.log('start_identity_pixels_reused',same_question=True,exact_badge_pixels=True)
    else:marker=flow.detector.read_question_marker(fresh,fresh=True)
    if dict(marker)!=dict(flow.identity):
        import time
        scoped=(isinstance(identity_scope,dict) and identity_scope.get('identity')==dict(flow.identity)
                and identity_scope.get('epoch')==getattr(flow.mouse,'interference_count',0)
                and identity_scope.get('total')==player['timer'][1]
                and time.monotonic()-identity_scope.get('started',0)<45)
        if set(dict(marker))=={'prompt','run'} or not scoped:return reject('identity',marker=dict(marker),scope=identity_scope,scoped=scoped)
    x,y,w,h=player['header'];bx,by,bw,bh=player['button']
    left=max(0,min(x,bx)-15);top=max(0,y-12);right=min(fresh.shape[1],max(x+w,bx+bw+330)+15);bottom=min(fresh.shape[0],by+bh+16)
    lines=[(np.asarray(q)+[left,top],t,s) for q,t,s in flow.detector.ui_lines(fresh[top:bottom,left:right],max_aspect=120)]
    from conversation_ocr import refine_timer_lines
    lines=refine_timer_lines(flow.detector,fresh,lines)
    actual=player_rows(lines,fresh).get('A')
    if not actual or actual['timer']!=player['timer'] or actual['timer'][0]!=0 or actual['control']!='play a':return reject('player_state',actual=actual,expected=player,lines=[t for _,t,s in lines])
    def center(rect):return np.array([rect[0]+rect[2]/2,rect[1]+rect[3]/2])
    # OCR ink bounds change with remote codec softness; the verified label's
    # center must remain on the same real control. Width/height alone do not
    # prove movement (the retained incident differed by 8 px in height).
    if np.max(np.abs(center(actual['button'])-center(player['button'])))>6:return reject('player_geometry',actual=actual,expected=player)
    x,y,w,h=box;left=max(0,x-16);top=max(0,y-12)
    lines=flow.detector.ui_lines(fresh[top:min(fresh.shape[0],y+h+12),left:min(fresh.shape[1],x+w+16)],max_aspect=30)
    if not any(s>=.6 and phrase_match(t,'Start listening')>=.8 for _,t,s in lines):return reject('start_label',lines=[t for _,t,s in lines])
    flow.log('start_gate_fresh_ocr_verified',identity_verified=True,zero_verified=True,control_verified=True)
    return True


def same_control(flow,fresh,player):
    """Re-identify the real control when codec changes defeat pixel matching."""
    from conversation_auto import player_rows
    x,y,w,h=player['header'];bx,by,bw,bh=player['button']
    left=max(0,min(x,bx)-15);top=max(0,y-12);right=min(fresh.shape[1],max(x+w,bx+bw+330)+15);bottom=min(fresh.shape[0],by+bh+16)
    lines=[(np.asarray(q)+[left,top],t,s) for q,t,s in flow.detector.ui_lines(fresh[top:bottom,left:right],max_aspect=120)]
    from conversation_ocr import refine_timer_lines
    lines=refine_timer_lines(flow.detector,fresh,lines)
    actual=player_rows(lines,fresh).get(player['name'])
    flow.detector.v2_same_control_debug={'expected':player,'actual':actual,
        'lines':[t for _,t,s in lines],'crop':[left,top,right,bottom]}
    if not actual or actual['control']!=player['control'] or actual['timer'][1]!=player['timer'][1]:return False
    if actual['control']!='pause' and actual['timer'][0]!=player['timer'][0]:return False
    for key in ('button','header'):
        a=actual[key];b=player[key]
        if abs(a[0]-b[0])>6 or abs(a[1]-b[1])>6:return False
    flow.log('player_control_fresh_ocr_verified',player=player['name'],control=actual['control'])
    return True
