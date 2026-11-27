"""Read a fixed player row from glyphs learned from verified OCR pixels.

No clock prediction: every timer character and the current control must match
an observed template exactly. Unknown glyphs, scrolling or reflow fall back.
"""
from copy import deepcopy
import cv2
import numpy as np
from playback import parse_timer
from player_pixel_cache import region


def glyphs(image,box,threshold=180):
    x,y,r,b=box
    patch=image[y:b,x:r]
    if not patch.size:return []
    mask=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)<threshold
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    boxes=[tuple(map(int,s[:4])) for s in stats[1:] if s[4]>0]
    small_limit=max((b[3] for b in boxes),default=0)*.4
    # A colon has two disconnected dots. Nearby digits may overlap its x
    # extent without touching; column runs would incorrectly join them.
    merged=[]
    for x,y,w,h in sorted(boxes,key=lambda q:(q[0],q[1])):
        for index,(a,b,c,d) in enumerate(merged):
            if h<small_limit and d<small_limit and min(x+w,a+c)>max(x,a):
                left=min(x,a);top=min(y,b)
                merged[index]=(left,top,max(x+w,a+c)-left,max(y+h,b+d)-top)
                break
        else:merged.append((x,y,w,h))
    return [mask[y:y+h,x:x+w].copy() for x,y,w,h in sorted(merged,key=lambda q:q[0])]


def decode_tile(tile,atlas,memo=None):
    """Exact decomposition when two adjacent digit bitmaps touch diagonally."""
    memo={} if memo is None else memo
    ys,xs=np.where(tile)
    if not len(xs):return None
    tile=tile[ys.min():ys.max()+1,xs.min():xs.max()+1]
    key=(tile.shape,tile.tobytes())
    if key in memo:return memo[key]
    labels={c for c,variants in atlas.items() if any(np.array_equal(tile,t) for t in variants)}
    if labels:
        result=labels.pop() if len(labels)==1 else None
        memo[key]=result;return result
    solutions=set()
    for cut in range(1,tile.shape[1]):
        a=decode_tile(tile[:,:cut],atlas,memo)
        if a is None:continue
        b=decode_tile(tile[:,cut:],atlas,memo)
        if b is not None:solutions.add(a+b)
        # Rasterized neighbours can acquire a one-column diagonal bridge.
        # Retain both complete, exact glyphs; allow at most two bridge pixels
        # only when each is attached to both glyphs in its 3-row neighbourhood.
        if cut+1<tile.shape[1] and int(tile[:,cut].sum())<=2:
            b=decode_tile(tile[:,cut+1:],atlas,memo)
            if b is not None:
                left=np.pad(tile[:,cut-1],1);right=np.pad(tile[:,cut+1],1)
                near_left=left[:-2]|left[1:-1]|left[2:]
                near_right=right[:-2]|right[1:-1]|right[2:]
                if np.all(~tile[:,cut]|(near_left&near_right)):solutions.add(a+b)
        if len(solutions)>1:break
    result=solutions.pop() if len(solutions)==1 else None
    memo[key]=result;return result


def labeled_parts(parts,text):
    """Align verified m:ss/m:ss text, preserving connected digit pairs."""
    if len(parts)==len(text):return list(text)
    import re
    match=re.fullmatch(r'(\d):(\d\d)/(\d):(\d\d)',text)
    if not match:return None
    candidates=[]
    for left in (1,2):
        for right in (1,2):
            labels=[match[1],':']+([match[2]] if left==1 else list(match[2]))+['/',match[3],':']+([match[4]] if right==1 else list(match[4]))
            if len(labels)!=len(parts):continue
            valid=True
            for label,tile in zip(labels,parts):
                h,w=tile.shape
                if label==':' and not (w<=3 and h>=3):valid=False
                elif label=='/' and not (h>=6 and w>=2):valid=False
                elif label.isdigit() and not (.2*h<=w<=h*(1.8 if len(label)==2 else .95)):valid=False
                if len(label)==2 and w<h*.85:valid=False
            if valid:candidates.append(labels)
    return candidates[0] if len(candidates)==1 else None


def digit_pair_parts(label,tile):
    """Crop two known digits from a verified pair; never draw new pixels."""
    if len(label)!=2 or not label.isdigit():return []
    h,w=tile.shape;cut=w//2;gap=w%2
    if gap and int(tile[:,cut].sum())>2:return []
    pieces=[]
    for c,part in zip(label,(tile[:,:cut],tile[:,cut+gap:])):
        ys,xs=np.where(part)
        if not len(xs):return []
        part=part[ys.min():ys.max()+1,xs.min():xs.max()+1]
        if part.shape[0]<h*.75 or not .25*h<=part.shape[1]<=h*.95:return []
        pieces.append((c,part.copy()))
    return pieces


def teach(flow,image,player,lines):
    if player['name'] not in ('A','B'):return
    from player_visual_profiles import remember_control
    remember_control(flow,image,player)
    from conversation_ocr import split_joined_lines
    lines=split_joined_lines(lines,image)
    bx,by,bw,bh=player['button']
    candidates=[(q,text) for q,text,score in lines or []
                if score>=.8 and parse_timer(text)==player['timer']
                and abs(float(np.asarray(q)[:,1].mean())-by-bh/2)<max(24,bh*2)
                and float(np.asarray(q)[:,0].min())>=bx+bw-3]
    if not candidates:return
    if len(candidates)>1:
        centers=[np.asarray(q).mean(axis=0) for q,_ in candidates]
        if max(float(np.max(np.abs(a-centers[0]))) for a in centers)>12:return
        # Regional refinement can emit a second decode of the same timer.
        # Same literal value and same physical row are one observation.
    q,text=candidates[0];q=np.asarray(q)
    x,y=np.floor(q.min(axis=0)).astype(int);r,b=np.ceil(q.max(axis=0)).astype(int)
    # Fixed generous width accommodates proportional digits without moving a
    # crop boundary for every second. Reject other text inside it via glyphs.
    top=max(0,y-6);bottom=min(image.shape[0],b+6)
    left=max(0,x-18,bx+bw+2)
    # OCR boxes sometimes clip the leading zero. Expand to its white gutter,
    # trimming the solid button background rather than clipping timer glyphs.
    strip=cv2.cvtColor(image[top:bottom,left:max(left+1,x)],cv2.COLOR_BGR2GRAY)
    solid=np.flatnonzero((strip<180).mean(axis=0)>.85) if strip.size else []
    if len(solid):left+=int(solid[-1])+2
    timer=(left,top,min(image.shape[1],max(r+12,x+180)),bottom)
    cache=getattr(flow,'player_clock_templates',{})
    old=cache.get(player['name'])
    identity=tuple(getattr(flow,'identity',()) or ())
    box=region(image,player)
    compatible=old is not None and old['identity']==identity and old['box']==box and old['shape']==image.shape
    if compatible:timer=old['timer']
    letters=''.join(text.split())
    if not set(letters)<=set('0123456789:/'):return
    from player_visual_profiles import load,compatible as match_profiles
    library=load(flow);choices=[]
    preferred=getattr(flow,'preferred_clock_threshold',180)
    thresholds=list(dict.fromkeys([old.get('threshold',preferred) if compatible else preferred,180,200,220]))
    for threshold in thresholds:
        parts=glyphs(image,timer,threshold)
        matched=match_profiles(library,letters,parts,threshold=threshold)
        labels=labeled_parts(parts,letters)
        if labels is not None and any(a!=b and np.array_equal(x,z) for a,x in zip(labels,parts) for b,z in zip(labels,parts)):labels=None
        choices.append((threshold,parts,matched,labels))
    selected=next((c for c in choices if c[2]),None) or next((c for c in choices if c[3] is not None),choices[0])
    threshold,parts,profiles,labels=selected
    if labels is None:labels=[];parts=[]
    atlas=deepcopy(old['atlas']) if compatible and old.get('threshold',180)==threshold else {}
    learned=list(zip(labels,parts))
    for label,tile in zip(labels,parts):learned.extend(digit_pair_parts(label,tile))
    for letter,tile in learned:
        # Never learn an ambiguous glyph as two different characters.
        if any(other!=letter and any(np.array_equal(tile,t) for t in tiles) for other,tiles in atlas.items()):continue
        variants=atlas.setdefault(letter,[])
        if not any(np.array_equal(tile,t) for t in variants):variants.append(tile)
    # Only exact profile matches supply unseen characters. Do not synthesize
    # digits, infer them from wall time, or accept a similar font/scale.
    if profiles:
        flow.verified_visual_profiles=profiles
        for profile in profiles:
            for c,tiles in profile['atlas'].items():
                variants=atlas.setdefault(c,[])
                for tile in tiles:
                    if not any(np.array_equal(tile,t) for t in variants):variants.append(tile.copy())
    states=list(old['states']) if compatible else []
    rx,ry,rr,rb=box;static=image[ry:rb,rx:rr].copy()
    tx,ty,tr,tb=timer
    static[max(0,ty-ry):tb-ry,max(0,tx-rx):tr-rx]=255
    states.append((static,deepcopy(player)))
    literals=list(old.get('literals',[])) if compatible else []
    literals.append((image[ty:tb,tx:tr].copy(),player['timer']))
    cache[player['name']]={'identity':identity,'box':box,'timer':timer,'shape':image.shape,'atlas':atlas,'states':states[-12:],
                          'profiles':profiles or (old.get('profiles',[]) if compatible else []),'literals':literals[-12:]}
    cache[player['name']]['threshold']=threshold
    flow.player_clock_templates=cache


def read(flow,image,anchor):
    flow.visual_read_reason='no_bound_player_template'
    saved=getattr(flow,'player_clock_templates',{}).get(anchor['name'])
    if saved is None or saved['shape']!=image.shape or saved['identity']!=tuple(getattr(flow,'identity',()) or ()):return None
    if saved['box']!=region(image,anchor):return None
    x,y,r,b=saved['box'];static=image[y:b,x:r].copy();tx,ty,tr,tb=saved['timer']
    static[max(0,ty-y):tb-y,max(0,tx-x):tr-x]=255
    matches=[p for pixels,p in saved['states'] if np.array_equal(pixels,static)]
    if not matches:
        flow.visual_read_reason='control_or_header_pixels_changed'
        # Timer movement and Play/Pause changes do not invalidate the layout.
        # Require the discovered heading pixels and an exact learned control.
        hx,hy,hw,hh=anchor['header']
        original=saved['states'][0][0]
        from player_visual_profiles import same_text_pixels
        if not same_text_pixels(image[hy:hy+hh,hx:hx+hw],original[hy-y:hy-y+hh,hx-x:hx-x+hw]):return None
        from player_visual_profiles import identify_control
        controls=[{'controls':getattr(flow,'player_control_templates',[])}]+(saved.get('profiles',[]) or getattr(flow,'verified_visual_profiles',[]))
        control=identify_control(controls,image,anchor)
        if control is None:return None
        label,button=control
        previous=saved['states'][-1][1]
        bx,by,bw,bh=button;ax,ay,aw,ah=anchor['button']
        if abs(bx+bw/2-ax-aw/2)>12 or abs(by+bh/2-ay-ah/2)>12:return None
        # Keep the discovered text anchor. An outer button rectangle is not
        # an OCR text quad; feeding it back into border detection can lose
        # Play B immediately after a Pause -> Play transition.
        matches=[{**previous,'control':label,'button':anchor['button']}]
    literals=[t for pixels,t in saved.get('literals',[]) if same_literal_pixels(pixels,image[ty:tb,tx:tr])]
    if literals:
        result=deepcopy(matches[-1]);result['timer']=literals[-1];return result
    text=''
    flow.visual_read_reason='unknown_or_ambiguous_timer_glyph'
    atlas={c:list(tiles) for c,tiles in saved['atlas'].items()}
    threshold=saved.get('threshold',180)
    profiles=[p for p in (saved.get('profiles',[]) or getattr(flow,'verified_visual_profiles',[])) if p.get('threshold',180)==threshold]
    for profile in profiles:
        for c,tiles in profile['atlas'].items():atlas.setdefault(c,[]).extend(tiles)
    for tile in glyphs(image,saved['timer'],threshold):
        decoded=decode_tile(tile,atlas)
        if decoded is None:return None
        text+=decoded
    timer=parse_timer(text)
    flow.visual_read_reason='timer_syntax_or_duration_mismatch'
    if timer is None or timer[1]!=matches[-1]['timer'][1] or timer[0]>timer[1]:return None
    result=deepcopy(matches[-1]);result['timer']=timer
    return result


def same_literal_pixels(a,b):
    """Allow codec edge colors in a known gray timer, never new strokes."""
    if a.shape!=b.shape or not a.size:return False
    if np.array_equal(a,b):return True
    left=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);right=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    if np.count_nonzero(np.abs(left.astype(np.int16)-right.astype(np.int16))>40)>8:return False
    return (min(np.count_nonzero(left<180),np.count_nonzero(right<180))>=10
            and not np.any((left<180)&(right>=235))
            and not np.any((right<180)&(left>=235)))
