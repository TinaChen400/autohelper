"""Bottom evidence from a real visible browser scrollbar, never click coordinates."""
import cv2,numpy as np
from v2_canvas import bounds

def bottom_evidence(image):
    left,top,width,height=bounds(image)
    pixels=image[top:top+height,left:left+width,:3]
    white=(pixels.min(axis=2)>=240).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(white,8)
    candidates=[tuple(map(int,row[:4])) for row in stats[1:] if row[2]>width*.75 and row[3]>height*.6]
    if len(candidates)!=1:return None
    x,y,w,h=candidates[0];edge=min(width,x+w)
    band=pixels[y:y+h,max(0,edge-22):edge]
    high=band.max(axis=2);low=band.min(axis=2)
    gray=((high-low<25)&(high>=85)&(high<=205)).astype(np.uint8)
    _,_,bars,_=cv2.connectedComponentsWithStats(gray,8)
    found=[]
    for bx,by,bw,bh,area in bars[1:]:
        if 3<=bw<=14 and bh>=45 and bh>=bw*8 and area>=bw*bh*.65:
            found.append((int(bx),int(by),int(bw),int(bh)))
    if len(found)!=1:return None
    bx,by,bw,bh=found[0]
    # Windows Chrome leaves its real bottom arrow/gutter below the thumb.
    if not 0<=h-(by+bh)<=22:return None
    return {'viewport':[left+x,top+y,w,h],
            'thumb':[left+max(0,edge-22)+bx,top+y+by,bw,bh],
            'bottom_gap':h-(by+bh),'basis':'actual_unique_vertical_thumb_at_visible_white_browser_panel_bottom'}
