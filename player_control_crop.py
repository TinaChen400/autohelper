"""Read discovered headings and controls without OCR of the intervening waveform."""
import cv2
import numpy as np


def read(detector, image, player):
    x,y,w,h=player['header'];bx,by,bw,bh=player['button']
    left=max(0,min(x,bx)-10)
    right=min(image.shape[1],max(x+w+15,bx+bw+230))
    bands=[(max(0,y-6),min(image.shape[0],y+h+6)),
           (max(0,by-8),min(image.shape[0],by+bh+16))]
    if bands[0][1]>=bands[1][0]:return None
    gap=16
    patches=[image[t:b,left:right] for t,b in bands]
    if any(not p.size for p in patches):return None
    canvas=np.full((sum(p.shape[0] for p in patches)+gap,right-left,3),255,np.uint8)
    offsets=[];row=0
    for (top,bottom),patch in zip(bands,patches):
        canvas[row:row+len(patch)]=patch
        offsets.append((row,row+len(patch),top));row+=len(patch)+gap
    lines=detector.ui_lines(cv2.resize(canvas,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
    result=[]
    for quad,text,score in lines or []:
        q=np.asarray(quad,dtype=float)/2
        owners=[(start,top) for start,end,top in offsets if q[:,1].min()>=start and q[:,1].max()<end]
        if len(owners)!=1:continue
        start,top=owners[0]
        result.append((q+np.array([left,top-start]),text,score))
    return result
