"""Read progress from the actual waveform marker, independent of timer fonts.

The initial duration is OCR-verified. Later readings are measured geometry,
explicitly labelled as such; no elapsed-wall-time prediction is used.
"""
from copy import deepcopy
import cv2
import numpy as np


def progress_marker(image,player):
    from conversation_listening import timeline_box
    colored=timeline_box(image,player)
    if colored is None:return None
    x,y,w,h=colored
    left=max(0,x-20);right=min(image.shape[1],x+w+round(image.shape[1]*.15))
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    stripe=gray[y+max(1,h//4):y+max(2,3*h//4),left:right]
    if not stripe.size:return None
    visible=(stripe.mean(axis=0)<250).astype(np.uint8)
    visible=cv2.morphologyEx(visible[None,:],cv2.MORPH_CLOSE,np.ones((1,11),np.uint8))[0]
    columns=np.flatnonzero(visible);groups=np.split(columns,np.flatnonzero(np.diff(columns)>1)+1)
    tracks=[g for g in groups if len(g) and left+g[0]<=x+w/2<=left+g[-1] and len(g)>=w]
    if len(tracks)!=1:return None
    a,b=left+int(tracks[0][0]),left+int(tracks[0][-1])
    top=max(0,y-2);bottom=min(image.shape[0],y+h+2)
    # Remote video compression can lift a black marker to gray ~90–115.
    # Keep the narrow/tall/unique geometry checks rather than dropping it.
    ink=(gray[top:bottom,max(0,a-3):min(image.shape[1],b+4)]<140).astype(np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(ink,8)
    markers=[]
    for cx,cy,cw,ch,area in stats[1:]:
        if 1<=cw<=5 and ch>=max(5,h*.55):markers.append(max(0,a-3)+cx+cw/2)
    if not markers or max(markers)-min(markers)>6:return None
    current=float(np.median(markers));fraction=float(np.clip((current-a)/max(1,b-a),0,1))
    return fraction,(int(a),int(y),int(b-a),int(h))


def read(flow,image,anchor):
    saved=getattr(flow,'player_pixel_cache',{}).get(anchor['name'])
    if saved is None or saved['shape']!=image.shape or saved['identity']!=tuple(getattr(flow,'identity',()) or ()):return None
    from player_visual_profiles import same_text_pixels,identify_control,load
    x,y,w,h=anchor['header']
    if not same_text_pixels(image[y:y+h,x:x+w],saved['frame'][y:y+h,x:x+w]):return None
    profiles=[{'controls':getattr(flow,'player_control_templates',[])}]+load(flow)
    control=identify_control(profiles,image,anchor)
    if control is None:return None
    label,_=control;total=anchor.get('timer',saved['player']['timer'])[1]
    completed=getattr(flow,'completed_player_epochs',{})
    if anchor['name'] in completed and label.startswith('play '):
        # A proved complete recording stays complete until this player is
        # clicked/seeked or manual input is observed. Re-reading its tiny timer
        # before starting the sibling player was spending another OCR round.
        flow.mouse.check_context(require_focus=False)
        epoch=getattr(flow.mouse,'interference_count',0)
        if isinstance(epoch,int) and completed[anchor['name']]==epoch:
            p=deepcopy(anchor);p.update(timer=(total,total),control=label,
                timer_source='completed_recording_state_reuse',timer_interval=[total,total])
            return p
    marker=progress_marker(image,anchor)
    previous=getattr(flow,'player_read_history',{}).get(anchor['name'])
    if marker is None:
        # This UI removes its cursor when playback finishes. A newly visible
        # Play label after a measured near-end Pause is terminal state evidence;
        # no elapsed-time prediction or unknown timer glyph is needed.
        if (not label.startswith('play ') or not previous or previous.get('control')!='pause'
                or previous['current']<total-1.5):return None
        p=deepcopy(anchor);p.update(timer=(total,total),control=label,
            timer_source='terminal_control_after_measured_near_end',
            measured_progress_seconds=previous['current'],timer_interval=[total,total])
        return p
    fraction,bar=marker;measured=fraction*total
    if label.startswith('play ') and fraction<.015 and previous and previous.get('control')=='pause':
        # A completed replay can reset its visual marker to the left edge.
        # Require a measured near-end observation, not wall-clock expiry.
        if previous['current']>=total-1.5:current=total
        else:return None
    elif label.startswith('play ') and fraction>.98:current=total
    else:current=min(total-1,int(np.floor(measured))) if label in ('pause','resume') else int(np.floor(measured))
    terminal=current==total and label.startswith('play ')
    p=deepcopy(anchor);p.update(timer=(current,total),control=label,
        timer_source='terminal_control_and_waveform_progress' if terminal else 'waveform_marker_geometry',
        measured_progress_seconds=measured,timer_interval=[total,total] if terminal else [max(0,measured-.25),min(total,measured+.25)],timeline_bounds=bar)
    flow.player_timeline_hits=getattr(flow,'player_timeline_hits',0)+1
    return p
