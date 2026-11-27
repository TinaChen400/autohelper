"""Resolve joined player-control/timer OCR using actual rendered button borders."""
import re
import cv2
import numpy as np
from playback import parse_timer


def separator_timer(text,total):
    """Decode only a missing current-time colon; retain every literal digit."""
    match=re.fullmatch(r'\s*(\d{3,4})\s*/\s*(\d{1,2}:\d{2})\s*',text)
    if not match:return None
    duration=parse_timer('0:00 / '+match[2])
    digits=match[1]
    if duration is None or duration[1]!=total or int(digits[-2:])>=60:return None
    current=int(digits[:-2])*60+int(digits[-2:])
    return (current,total) if current<=total else None


def reread_player_rows(detector,image,lines,players):
    """Read missing player rows locally before navigating away from them."""
    from conversation_auto import player_rows
    candidates=[]
    for quad,text,score in lines or []:
        if score<.75:continue
        label=re.sub(r'[^a-z0-9]','',text.lower())
        heading=re.fullmatch(r'conversation([ab58])',label)
        control=re.fullmatch(r'play([ab])',label)
        if not (heading or control):continue
        name=(heading or control)[1].upper()
        if name in players:continue
        q=np.asarray(quad);x,y=q.min(axis=0);right,bottom=q.max(axis=0)
        h=bottom-y
        top=max(0,int(y)-(8 if heading else 180))
        end=min(image.shape[0],int(bottom)+(max(180,int(h*10)) if heading else 24))
        left=max(0,int(x)-20);stop=min(image.shape[1],int(right)+300)
        # Rating choices also say "Conversation A/B". They are not audio
        # headings. Require a nearby actual control/timer before spending OCR
        # on this crop; otherwise every visible rating row caused a retry.
        supported=False
        for nearby_quad,nearby_text,nearby_score in lines:
            if nearby_score<.75:continue
            center=np.asarray(nearby_quad).mean(axis=0)
            if not (left<=center[0]<=stop and top<=center[1]<=end):continue
            timer_like=re.fullmatch(r'[\dOo:. ]+[/|][\dOo:. ]+',nearby_text.strip())
            control_like=re.match(r'^(?:Play\s*[AB]?|Pause|Payse|Resume|Replay)(?:\s*\d|\s*$)',nearby_text.strip(),re.I)
            if timer_like or control_like:supported=True;break
        if not supported:continue
        candidates.append((left,top,stop,end))
    result=list(lines)
    for left,top,stop,end in dict.fromkeys(candidates):
        crop=image[top:end,left:stop]
        if not crop.size:continue
        local=[(np.asarray(q)/2+[left,top],text,score)
               for q,text,score in detector.ui_lines(cv2.resize(
                   crop,None,fx=2,fy=2,interpolation=cv2.INTER_LINEAR),max_aspect=24)]
        local=refine_timer_lines(detector,image,local)
        if not any(parse_timer(text) is not None for _,text,_ in local):
            # The enlarged pass may lose a colon that the native pass read.
            # Reuse only literal timer text from these same frozen pixels.
            local.extend(entry for entry in lines if parse_timer(entry[1]) is not None
                         and left<=np.asarray(entry[0])[:,0].mean()<=stop
                         and top<=np.asarray(entry[0])[:,1].mean()<=end)
        recovered=player_rows(local,image)
        if not any(name in ('A','B') and name not in players for name in recovered):continue
        # Replace this region rather than introducing duplicate timer boxes.
        result=[entry for entry in result if not (
            left<=np.asarray(entry[0])[:,0].mean()<=stop and
            top<=np.asarray(entry[0])[:,1].mean()<=end)]+local
        players=player_rows(result,image)
    return result


def refine_timer_lines(detector,image,lines):
    result=[]
    for quad,text,score in lines or []:
        normalized=re.sub(r'\s+','',text)
        if (parse_timer(text) is not None or
                re.fullmatch(r'[\dOo:.]+[/|][\dOo:.]+',normalized) is None):
            result.append((quad,text,score));continue
        q=np.asarray(quad);x,y=np.floor(q.min(axis=0)).astype(int);r,b=np.ceil(q.max(axis=0)).astype(int)
        x=max(0,x-4);y=max(0,y-4);r=min(image.shape[1],r+4);b=min(image.shape[0],b+4)
        crop=image[y:b,x:r]
        if not crop.size:result.append((quad,text,score));continue
        refined=detector.ui_lines(cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
        valid=[(np.asarray(q)/3+[x,y],t,s) for q,t,s in refined if s>=.8 and parse_timer(t) is not None]
        # Do not insert missing punctuation by inference; only use reread pixels.
        if len(valid)==1:
            result.extend(valid);continue
        # Compression often erases a faint colon only after cubic resize.
        # Read the original RGB timer at two linear scales before binarizing;
        # punctuation and every digit must be literally observed in both.
        rgb_votes=[]
        for scale in (2,4):
            sample=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
            decoded=detector.ui_lines(sample)
            choices=[(np.asarray(q)/scale+[x,y],t,s) for q,t,s in decoded
                     if s>=.8 and parse_timer(t) is not None]
            if len(choices)==1:rgb_votes.append(choices[0])
        if len(rgb_votes)==2 and parse_timer(rgb_votes[0][1])==parse_timer(rgb_votes[1][1]):
            result.append(rgb_votes[0]);continue
        votes=[]
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        for threshold in (180,210):
            binary=cv2.threshold(gray,threshold,255,cv2.THRESH_BINARY)[1]
            sample=cv2.resize(binary,None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST)
            try:decoded,_=detector.ocr(sample,use_det=False,use_cls=False)
            except Exception:continue
            choices=[(parse_timer(t),t,float(s)) for t,s in decoded or [] if s>=.85 and parse_timer(t) is not None]
            if len(choices)==1:votes.append(choices[0])
        if len(votes)==2 and votes[0][0]==votes[1][0]:
            result.append((quad,votes[0][1],min(votes[0][2],votes[1][2])))
        else:result.append((quad,text,score))
    return result


def joined_control(text):
    match=re.fullmatch(r'\s*(Play(?:\s*[AB])?|Replay|Pause|Payse|Resume)\s*(\d[^\n]*)',text,re.I)
    if not match:return None
    timer=parse_timer(match[2])
    if timer is None:return None
    label=match[1].strip()
    if label.lower()=='payse':label='Pause'
    return label,timer,match[2]


def button_bounds(image,quad):
    q=np.asarray(quad);x,y=np.floor(q.min(axis=0)).astype(int);r,b=np.ceil(q.max(axis=0)).astype(int)
    # Joined rows often contain a pale Pause button with no visible border.
    # Split at an actual blank pixel gap, rather than estimating character widths.
    tight=image[max(0,y):min(image.shape[0],b+1),max(0,x):min(image.shape[1],r+1)]
    if tight.size:
        ink=cv2.cvtColor(tight,cv2.COLOR_BGR2GRAY)<180
        columns=np.flatnonzero(ink.any(axis=0))
        breaks=[(a,z) for a,z in zip(columns,columns[1:])
                if z-a>=max(6,(b-y)*.25) and a-columns[0]>=20 and columns[-1]-z>=35]
        breaks.sort(key=lambda gap:gap[1]-gap[0],reverse=True)
        if breaks and (len(breaks)==1 or breaks[0][1]-breaks[0][0]>1.5*(breaks[1][1]-breaks[1][0])):
            edge,_=breaks[0];ys,xs=np.nonzero(ink[:,:edge+1])
            if len(xs):return (x+int(xs.min()),y+int(ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1))
    left=max(0,x-15);top=max(0,y-18);right=min(image.shape[1],r+8);bottom=min(image.shape[0],b+18)
    crop=image[top:bottom,left:right]
    if not crop.size:return None
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    masks=[(gray<90).astype('uint8')*255,
           (((gray>=225)&(gray<=253))&(hsv[:,:,1]<35)).astype('uint8')*255]
    candidates=[]
    for mask in masks:
        # Close holes left by text while retaining the filled button boundary.
        closed=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            bx,by,w,h=cv2.boundingRect(contour);bx+=left;by+=top
            if not (25<=w<=150 and 20<=h<=60 and 1.1<=w/h<=6):continue
            if not (bx<=x+5 and bx+w>x+20 and by<=y+5 and by+h>=b-5):continue
            if cv2.contourArea(contour)/(w*h)<.7:continue
            if by<=top or by+h>=bottom:continue
            box=(bx,by,w,h)
            if box not in candidates:candidates.append(box)
    return candidates[0] if len(candidates)==1 else None


def split_joined_lines(lines,image):
    result=[]
    for quad,text,score in lines or []:
        joined=joined_control(text)
        if joined is None or score<.8:
            result.append((quad,text,score));continue
        box=button_bounds(image,quad)
        if box is None:
            result.append((quad,text,score));continue
        x,y,w,h=box;q=np.asarray(quad);r,b=q.max(axis=0);top=q[:,1].min()
        if r<=x+w:result.append((quad,text,score));continue
        label,_timer,timertext=joined
        result.append((np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]]),label,score))
        # Timer geometry is used for ownership only; it is never a click target.
        result.append((np.array([[x+w+1,top],[r,top],[r,b],[x+w+1,b]]),timertext,score))
    return result
