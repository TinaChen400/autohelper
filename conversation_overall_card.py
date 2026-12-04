"""Verify the fully enclosed overall/rationale variant without a reject link."""
import re
import cv2
import numpy as np


def closed_cards(image):
    height,width=image.shape[:2]
    # Native remote frames can break a one-pixel pale border at codec seams.
    # Close only gaps within three pixels; completeness still requires the
    # actual enclosed panel, all literal fields and the textarea below.
    raw=cv2.Canny(image,8,30)
    for edges in (raw,cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))):
        contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        boxes=[]
        for contour in contours:
            x,y,w,h=cv2.boundingRect(contour)
            if not (width*.25<w<width*.85 and height*.2<h<height*.8
                    and height*.15<y and 2<x and x+w<width-2 and y+h<height-2
                    and cv2.contourArea(contour)>.9*w*h):continue
            if not any(max(abs(a-b) for a,b in zip((x,y,w,h),old))<=6 for old in boxes):
                boxes.append((x,y,w,h))
        if boxes:return boxes
    return []


def read_complete_card(detector,image):
    from conversation_form import observed_screen,is_overall_rationale_heading,rationale_minimum
    boxes=closed_cards(image)
    if len(boxes)!=1:return None
    x,y,w,h=boxes[0];left=max(0,x-6);top=max(0,y-6);right=min(image.shape[1],x+w+6)
    crop=image[top:,left:right]
    scale=2
    enlarged=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
    local=detector.ui_lines(enlarged,max_aspect=120)
    if not isinstance(local,(list,tuple)):return None
    lines=[(np.asarray(q)/scale+[left,top],text,score) for q,text,score in local]
    from rating_reader import option_name
    anchors=[(np.asarray(q),option_name(t)) for q,t,s in lines if s>=.8 and option_name(t) in ('Response A','Response B')]
    if len(anchors)==2 and {n for _,n in anchors}=={'Response A','Response B'}:
        centers=[q[:,1].mean() for q,_ in anchors]
        boundary=max(q[:,0].max() for q,_ in anchors)
        height=max(q[:,1].max()-q[:,1].min() for q,_ in anchors)
        if abs(centers[0]-centers[1])<height:
            repaired=[]
            for q,t,s in lines:
                # Re-read unknown text only on the independently found option
                # row, to the right of actual A/B. Never infer a missing label.
                if (option_name(t) is None and re.fullmatch(r'[A-Za-z. ]{4,14}',t)
                        and q[:,0].min()>boundary
                        and abs(q[:,1].mean()-sum(centers)/2)<height):
                    a,b=q.min(axis=0).astype(int);c,d=q.max(axis=0).astype(int)
                    patch=image[max(0,b-2):min(image.shape[0],d+3),max(0,a-2):min(image.shape[1],c+3)]
                    response=detector.ocr(cv2.resize(patch,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),use_det=False,use_cls=False)
                    if not isinstance(response,(tuple,list)) or len(response)!=2:return None
                    words,_=response
                    literal=[(v,score) for v,score in words or [] if score>=.9 and option_name(v) in ('Both Good','Both Bad')]
                    if len(literal)==1:t,s=literal[0]
                repaired.append((q,t,s))
            lines=repaired
    text=' '.join(t for _,t,s in lines if s>=.8)
    compact=re.sub('[^a-z]','',text.lower())
    # Preserve the registered reject-link path; this branch proves completeness
    # from the current panel and textarea's four closed borders instead.
    if 'cannotevaluatethispair' in compact:return None
    headings=[q for q,t,s in lines if s>=.9 and re.sub('[^a-z]','',t.lower())=='comparethetwoconversations']
    reasons=[q for q,t,s in lines if s>=.8 and is_overall_rationale_heading(t)]
    if len(headings)!=1 or len(reasons)!=1 or rationale_minimum(text)!=50:return None
    def inside(q):
        a,b=np.asarray(q).min(axis=0);c,d=np.asarray(q).max(axis=0)
        return x<=a<c<=x+w and y<=b<d<=y+h
    if not all(inside(q) for q in headings+reasons):return None
    reason_bottom=np.asarray(reasons[0])[:,1].max()
    edges=cv2.morphologyEx(cv2.Canny(image,8,30),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    fields=[]
    for contour in contours:
        a,b,c,d=cv2.boundingRect(contour)
        if (x<a and a+c<x+w and reason_bottom<b and b+d<y+h
                and c>w*.7 and d>=35 and cv2.contourArea(contour)>.9*c*d):
            fields.append((a,b,c,d))
    if not fields:return None
    proof={'panel':[x,y,w,h],'rationale_field':max(fields,key=lambda b:b[2]*b[3]),
           'basis':'closed_panel_and_textarea_borders_plus_literal_fields_and_footer'}
    screen=observed_screen(image,lines,complete_overall_card=proof)
    if screen is None or not screen.get('overall_only') or len(screen['rows'])!=1:return None
    row=screen['rows'][0]
    if not inside(np.array([[row['label_box'][0],row['label_box'][1]],
                            [row['label_box'][0]+row['label_box'][2],row['label_box'][1]+row['label_box'][3]]])):return None
    if screen['submit_boxes'][0][1]<y+h:return None
    screen['complete_overall_card_instructions']=[{'text':t,'score':float(s)} for _,t,s in lines]
    if all(label in compact for label in ('judgehowitisspoken','notwhichvoices','audioquality')):
        screen['preference_scope']='spoken_delivery'
    return screen
