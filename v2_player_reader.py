"""Read bound player labels separately so Pause cannot merge with the clock."""
import re
import cv2

def clock(text,total):
    text=re.sub(r'\s+','',text)
    match=re.fullmatch(r'(\d{1,2})[:.]?(\d{2})/(\d{1,2})[:.]?(\d{2})',text)
    if not match:return None
    m,s,n,t=map(int,match.groups())
    if max(s,t)>=60:return None
    current,duration=m*60+s,n*60+t
    return (current,duration) if duration==total and 0<=current<=duration else None

def read(detector,image,anchor):
    detector.v2_player_readings=[]
    def crop(box,pad):
        x,y,w,h=map(int,box)
        return image[max(0,y-pad):min(image.shape[0],y+h+pad),max(0,x-pad):min(image.shape[1],x+w+pad)]
    def text(pixels,scale=2):
        if not pixels.size:return None
        result=detector.ocr(cv2.resize(pixels,None,fx=scale,fy=scale),use_det=False,use_cls=False)
        if not isinstance(result,(tuple,list)) or len(result)!=2:return None
        values,_=result
        detector.v2_player_readings.append({'shape':pixels.shape,'scale':scale,'values':values})
        values=[t for t,s in values or () if s>=.85]
        return values[0] if len(values)==1 else None
    heading=text(crop(anchor['header'],8))
    if not heading or re.sub('[^a-z]','',heading.lower())!='conversation'+anchor['name'].lower():return None
    control=text(crop(anchor['button'],4))
    key=re.sub('[^a-z]','',control.lower()) if control else ''
    if key not in ('pause','play'+anchor['name'].lower()):return None
    x,y,w,h=map(int,anchor['button'])
    timer=crop((x+w+round(h*.75),y,210,h),4)
    readings=[clock(text(timer,scale) or '',anchor['timer'][1]) for scale in (2,3)]
    if readings[0] is None or readings[0]!=readings[1]:return None
    return {**anchor,'timer':readings[0],'control':'pause' if key=='pause' else 'play '+anchor['name'].lower()}
