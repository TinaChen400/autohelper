"""Bounded native label reads for the existing two-rating audio page."""
import re
import numpy as np

def read(detector,image):
    import cv2
    from vision import player_buttons,associate
    h,w=image.shape[:2]
    buttons=[item for item in player_buttons(image,threshold=170)
             if h*.3<item[0][1]<h*.85]
    if len(buttons)!=2:return None
    buttons.sort(key=lambda item:item[0][0])
    (ax,ay,aw,ah),(bx,by,bw,bh)=[item[0] for item in buttons]
    if bx-ax<w*.12 or abs(ay-by)>max(ah,bh)*2:return None
    lines=[]
    def crop(left,top,right,bottom):
        left=max(0,int(left));top=max(0,int(top));right=min(w,int(right));bottom=min(h,int(bottom))
        if right<=left or bottom<=top:return
        # The old cached-layout reader recognizes known single-line labels
        # directly. Use measured ink rows here instead of detecting the whole
        # page (which also detects the audio waveforms as text).
        gray=cv2.cvtColor(image[top:bottom,left:right],cv2.COLOR_BGR2GRAY)
        ink=gray<210
        ink[:,ink.mean(axis=0)>.6]=False
        ink[ink.mean(axis=1)>.8,:]=False
        rows=np.flatnonzero(ink.sum(axis=1)>=2)
        groups=np.split(rows,np.where(np.diff(rows)>2)[0]+1) if len(rows) else []
        for group in groups:
            y1,y2=int(group[0]),int(group[-1])+1
            if not 5<=y2-y1<=40:continue
            cols=np.flatnonzero(ink[y1:y2].any(axis=0))
            parts=np.split(cols,np.where(np.diff(cols)>max(12,round((y2-y1)*.9)))[0]+1) if len(cols) else []
            for part in parts:
                x1,x2=int(part[0]),int(part[-1])+1
                if x2-x1<5:continue
                patch=image[max(top,top+y1-2):min(bottom,top+y2+2),
                            max(left,left+x1-2):min(right,left+x2+2)]
                decoded,_=detector.ocr(patch,use_det=False,use_cls=False)
                if len(decoded or [])!=1:continue
                text,score=decoded[0]
                if score<.8:continue
                q=np.array([[left+x1,top+y1],[left+x2,top+y1],
                            [left+x2,top+y2],[left+x1,top+y2]])
                lines.append((q,text,float(score)))
    crop(ax-45,max(ay,by)+ah+20,ax+w*.3,min(h-45,max(ay,by)+h*.26))
    detector.last_dual_startup_lines=lines
    labels={re.sub('[^a-z]','',t.lower()) for q,t,s in lines if s>=.8}
    if not {'naturalness','overallpreference'}<=labels:return None
    # Headings sit above waveform/metadata. Never OCR waveform pixels.
    for x,y,bw,bh in [item[0] for item in buttons]:
        crop(x-45,y-h*.17,x+min(w*.25,400),y-h*.085)
    labels={re.sub('[^a-z]','',t.lower()) for q,t,s in lines if s>=.8}
    if not {'responsea','naturalness','overallpreference'}<=labels:return None
    if not any(t.startswith('responseb') for t in labels):return None
    crop(0,h*.105,w*.56,min(ay,by)-h*.28)
    targets,issues=associate(lines,buttons,image.shape)
    targets,issues=detector.include_locked(image,lines,targets,issues)
    if set(targets)!={'A','B'} or targets['A'].state=='locked':return None
    from vision import classify_task
    if classify_task(targets,lines,image.shape)[0]!=('A','B'):return None
    confirmed=detector.compact_marker_consensus(image,lines)
    if confirmed is None:confirmed=detector.marker_consensus(image,lines)
    if confirmed is None:return None
    lines=list(confirmed)
    return targets,lines
