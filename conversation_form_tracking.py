"""Conservative pixel relocation for vertical page scroll, no repeated OCR.

The caller verifies a fresh question ID first. This is not question detection.
Zoom/reflow, offscreen controls and changed option text require new OCR.
"""
from copy import deepcopy
import cv2
import numpy as np

def same_option_pixels(before,after):
    from player_visual_profiles import same_text_pixels
    if same_text_pixels(before,after):return True
    if before.shape!=after.shape or not before.size:return False
    a=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(after,cv2.COLOR_BGR2GRAY)
    # Disabled/outlined remote buttons can have fewer than ten pixels below
    # 120. Require real ink at 140 and preserve every stroke in both directions;
    # do not accept a different letter merely because whole-label NCC is high.
    left=a<140;right=b<140
    if (min(np.count_nonzero(left),np.count_nonzero(right))>=10
            and not np.any(left & (b>=225)) and not np.any(right & (a>=225))):return True
    # Selected orange/dark controls use light letters; outlined controls use
    # dark letters. Compare their actual contrast strokes with a white
    # background so a codec change in the button fill cannot become a defect.
    def contrast_ink(gray):
        background=float(np.median(gray))
        contrast=gray.astype(float)-background if background<210 else background-gray.astype(float)
        return 255-np.clip(contrast*255/70,0,255)
    a,b=contrast_ink(a),contrast_ink(b);left=a<100;right=b<100
    return (min(np.count_nonzero(left),np.count_nonzero(right))>=10
            and not np.any(left & (b>=225)) and not np.any(right & (a>=225)))


def after_verified_input(before,screen,image):
    """Rebind known rows after textarea focus/reflow, with no label OCR.

    Only called after the exact entered text was read back in the same task.
    Every original label and every option glyph must independently match.
    """
    if before.shape!=image.shape:return None
    source=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    height,width=gray.shape;result=deepcopy(screen)
    from player_visual_profiles import same_text_pixels
    for old,row in zip(screen['rows'],result['rows']):
        x,y,w,h=map(int,old['label_box']);patch=source[y:y+h,x:x+w]
        if patch.shape!=(h,w) or patch.std()<5:return None
        left=max(0,x-5);right=min(width,x+w+5);top=round(height*.115);bottom=round(height*.92)
        scores=cv2.matchTemplate(gray[top:bottom,left:right],patch,cv2.TM_CCOEFF_NORMED)
        matches=[]
        for _ in range(3):
            _,peak,_,(px,py)=cv2.minMaxLoc(scores)
            # Textarea character counters can shift the rows by a fractional
            # CSS pixel. Codec edge changes lower correlation even when the
            # strong letter strokes still match exactly in both directions.
            if peak<.92:break
            nx,ny=left+px,top+py
            if same_text_pixels(before[y:y+h,x:x+w],image[ny:ny+h,nx:nx+w]):matches.append((nx,ny))
            scores[max(0,py-h):py+h+1,:]=-1
        if len(matches)!=1:return None
        nx,ny=matches[0];dx,dy=nx-x,ny-y
        row['label_box']=(nx,ny,w,h)
        for name,box in old['options'].items():
            a,b,c,d=map(int,box);na,nb=a+dx,b+dy
            if na<0 or nb<top or na+c>width or nb+d>bottom:return None
            p=source[b:b+d,a:a+c];q=gray[nb:nb+d,na:na+c]
            if (p.shape!=q.shape or p.std()<5 or float(cv2.matchTemplate(q,p,cv2.TM_CCOEFF_NORMED)[0,0])<.90
                    or not same_option_pixels(before[b:b+d,a:a+c],image[nb:nb+d,na:na+c])):return None
            row['options'][name]=(na,nb,c,d)
    from rating_reader import refresh_selections,submit_enabled
    result['rows']=refresh_selections(image,result['rows'])
    result['submit_enabled']=submit_enabled(image,result['submit_boxes'])
    return result


def after_verified_input_ocr(detector,before,screen,image,field):
    """Fresh semantic read after exact owned text, when codec glyphs differ."""
    if before.shape!=image.shape:return None
    from conversation_form import checked_screen,observed_screen
    from rating_reader import judgment_name
    from player_visual_profiles import same_text_pixels
    try:current=checked_screen(detector,image)
    except RuntimeError:
        try:current=observed_screen(image,detector.rating_lines(image))
        except RuntimeError:return None
        if current is None:return None
    old_rows=screen['rows'];new_rows=current['rows']
    if len(old_rows)!=len(new_rows) or {r['key'] for r in old_rows}!={r['key'] for r in new_rows}:return None
    offsets=[]
    for old in old_rows:
        new=next(r for r in new_rows if r['key']==old['key'])
        if {judgment_name(k) for k in old['options']}!={judgment_name(k) for k in new['options']}:return None
        options={judgment_name(k):box for k,box in new['options'].items()}
        for name,(ox,oy,ow,oh) in old['options'].items():
            nx,ny,nw,nh=options[judgment_name(name)]
            if (abs(ox+ow/2-nx-nw/2)>8 or abs(ow-nw)>8 or abs(oh-nh)>8
                    or abs((ny-new['label_box'][1])-(oy-old['label_box'][1]))>6):return None
        old_choice=judgment_name(old['selected']) if old.get('selected') else None
        new_choice=judgment_name(new['selected']) if new.get('selected') else None
        if old.get('selection_state')!=new.get('selection_state') or old_choice!=new_choice:return None
        x,y,w,h=map(int,old['label_box']);nx,ny,_,_=map(int,new['label_box'])
        if abs(nx-x)>5:return None
        patch=before[y:y+h,x:x+w]
        left=max(0,nx-6);top=max(0,ny-6)
        area=image[top:ny+h+7,left:nx+w+7]
        if area.shape[0]<h or area.shape[1]<w:return None
        scores=cv2.matchTemplate(cv2.cvtColor(area,cv2.COLOR_BGR2GRAY),cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY),cv2.TM_CCOEFF_NORMED)
        _,peak,_,(px,py)=cv2.minMaxLoc(scores);ax,ay=left+px,top+py
        if peak<.92 or not same_text_pixels(patch,image[ay:ay+h,ax:ax+w]):return None
        if abs(ax-x)>5:return None
        offsets.append((y,ay-y))
    above=[dy for y,dy in offsets if y<field[1]]
    if not above:return None
    baseline=above[0]
    if abs(baseline)>8 or any(abs(dy-baseline)>3 for dy in above):return None
    if any(not baseline-3<=dy<=baseline+35 for y,dy in offsets if y>=field[1]):return None
    return current


def relocate(bound,image):
    before,old=bound
    if before.shape!=image.shape:return None
    height,width=image.shape[:2]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    source=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY)
    shifts=[]
    for row in old['rows']:
        x,y,w,h=map(int,row['label_box'])
        anchors=[(x,y,w,h)]
        # A separate option glyph anchors a one-row form even when its
        # description has scrolled outside the viewport.
        if len(old['rows'])==1:
            anchors.append(tuple(map(int,next(iter(row['options'].values())))))
        for ax,ay,aw,ah in anchors:
            patch=source[ay:ay+ah,ax:ax+aw]
            if patch.shape!=(ah,aw) or patch.std()<5:return None
            left=max(0,ax-4);right=min(width,ax+aw+4)
            region=gray[round(height*.115):height-40,left:right]
            if region.shape[0]<ah:return None
            score=cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED)
            _,peak,_,point=cv2.minMaxLoc(score)
            px,py=point
            if peak<.97:return None
            # Reject repeated/ambiguous labels instead of taking the first.
            alternate=score.copy()
            alternate[max(0,py-ah):py+ah+1,max(0,px-aw):px+aw+1]=-1
            if alternate.max()>peak-.04:return None
            shifts.append((left+px-ax,round(height*.115)+py-ay))
    if len(shifts)<2:return None
    dx,dy=map(int,np.rint(np.median(shifts,axis=0)))
    if abs(dx)>4 or any(abs(a-dx)>2 or abs(b-dy)>2 for a,b in shifts):return None
    screen=deepcopy(old)
    for row in screen['rows']:
        x,y,w,h=row['label_box'];row['label_box']=(x+dx,y+dy,w,h)
        if y+dy<round(height*.12) or y+h+dy>round(height*.92):return None
        for name,box in row['options'].items():
            x,y,w,h=map(int,box);nx,ny=x+dx,y+dy
            if nx<0 or ny<round(height*.12) or nx+w>width or ny+h>round(height*.92):return None
            a=source[y:y+h,x:x+w];b=gray[ny:ny+h,nx:nx+w]
            if a.shape!=b.shape or a.std()<5:return None
            if float(cv2.matchTemplate(b,a,cv2.TM_CCOEFF_NORMED)[0,0])<.93:return None
            row['options'][name]=(nx,ny,w,h)
    # Submit lives in a fixed footer. Require its label to remain at the
    # observed location; do not move it by the document scroll offset.
    for x,y,w,h in old['submit_boxes']:
        a=source[y:y+h,x:x+w];b=gray[y:y+h,x:x+w]
        if a.std()<5 or float(cv2.matchTemplate(b,a,cv2.TM_CCOEFF_NORMED)[0,0])<.97:return None
    # Align only the old form area for the existing static-pixel guard.
    boxes=[r['label_box'] for r in old['rows']]+[b for r in old['rows'] for b in r['options'].values()]
    x=max(0,int(min(b[0] for b in boxes))-12);right=min(width,int(max(b[0]+b[2] for b in boxes))+12)
    top_limit=round(height*.12);bottom_limit=round(height*.92)
    y=max(top_limit,int(min(b[1] for b in boxes))-65,top_limit-dy)
    bottom=min(bottom_limit,int(max(b[1]+b[3] for b in boxes))+40,bottom_limit-dy)
    if y+dy<height*.115 or bottom+dy>height-40 or x+dx<0 or right+dx>width:return None
    aligned=image.copy();aligned[y+dy:bottom+dy,x+dx:right+dx]=before[y:bottom,x:right]
    return (aligned,screen),{'dx':int(dx),'dy':int(dy),'anchors':len(shifts)}
