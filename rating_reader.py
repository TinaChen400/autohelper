"""Read rating rows and their selected states from visible pixels."""
import re
from difflib import get_close_matches
import cv2
import numpy as np


def is_overall_rationale_heading(text):
    """Recognize the observed l/t OCR substitution in this exact heading."""
    compact=re.sub(r'[^a-z]','',text.lower())
    return any(label in compact for label in
               ('rationaleforoverallpreference','rationateforoverallpreference'))


def dimension_key(text):
    name=re.sub(r'[^a-z]','',text.lower())
    names={'audioandrecordingquality':'quality','audioquality':'quality',
            'personalikenessspeakersimilarity':'speaker','speakersimilarity':'speaker','personalikeness':'speaker',
            'pronunciationfaithfulness':'pronunciation','pronunciationclarity':'pronunciation',
            'pronunciationandclarity':'pronunciation','naturalness':'naturalness',
            'overallpreference':'overall','overallpreterence':'overall','dominantfactor':'factor',
            'voicestyleinstructionfollowing':'instruction_following',
            'voiceandstyleinstructionfollowing':'instruction_following',
            'speakingstyleinstructionfollowing':'instruction_following',
            'responsivenesstotheotherspeaker':'responsiveness',
            'conversationalresponsiveness':'responsiveness',
            'conversationalnaturalness':'naturalness',
            'conversationahumanorai':'human_a','conversationbhumanorai':'human_b',
            'conversationahumanoral':'human_a','conversationbhumanoral':'human_b'}
    if name in names:return names[name]
    # Long labels can contain one OCR character substitution on remote pixels.
    # Require a unique, almost exact known label; ordinary prose is not a label.
    matches=get_close_matches(name,names,n=2,cutoff=.96) if len(name)>=18 else []
    return names[matches[0]] if len(matches)==1 else None


def judgment_name(option):
    return {'Response A':'A','Response B':'B','Human recording':'真人','AI-generated':'AI','N/A':'不适用'}.get(option,dimension_key(option) or option)


def question_marker(lines):
    text=' '.join(text for _,text,score in lines if score>=.75)
    # Observed complete badge strings on Nov 12. Match the WHOLE badge,
    # normalize field labels only, and leave both literal digit strings intact.
    badges=[]
    for _,label,score in lines:
        if score>=.75:
            observed=re.fullmatch(r'\s*Rrompt\s*#?\s*(\d{5,12})\s*[·.-]?\s*Run\s*#?\s*(\d{5,12})\s*',label,re.I)
            if observed:badges.append((('prompt',observed[1]),('run',observed[2])))
        if score<.85:continue
        badge=re.fullmatch(r'\s*(?:Prorpt\s*#?\s*|Propt\s*#?\s*|Prowpts?\s*#?\s*|Prmpts?\s*#?\s*)(\d{5,})\s*[·-]?\s*Ru[nm]\s*#?\s*(\d{5,})\s*',label,re.I)
        if badge:badges.append((('prompt',badge[1]),('run',badge[2])))
    if badges and len(set(badges))==1:
        canonical=re.findall(r'(Prompt|Run)\s*#?\s*(\d+)',text,re.I)
        if all(dict(badges[0]).get(k.lower())==v for k,v in canonical):return badges[0]
    # Tiny remote field labels are observed as Pr0mpt, PIompt or Pzompt even after
    # native-pixel refinement. Admit these exact label confusions only; the
    # identifier digits are still read literally and never corrected here.
    return tuple(('run' if name.lower()=='run' else 'prompt',number)
                 for name,number in re.findall(r'(P[rIl1][o0]mpt?|Prampt|Prcmpt|Pzompt|Run)\s*#?\s*(\d+)',text,re.I))


def marker_changed(expected, observed, *, form_reset=False):
    """A Run OCR variation alone cannot send an evaluated task to recording.

    Runs can differ under the same prompt, but that boundary needs the form
    reset after submission as corroboration. Missing IDs are inconclusive.
    """
    expected,observed=dict(expected or ()),dict(observed or ())
    if 'prompt' in expected and 'prompt' in observed:
        if len(expected['prompt'])>=5 and len(observed['prompt'])<5:
            return False
        if expected['prompt']!=observed['prompt']:
            from question_identity import one_digit_edit
            truncated=(min(len(expected['prompt']),len(observed['prompt']))>=5 and
                       len(expected['prompt'])!=len(observed['prompt']) and
                       one_digit_edit(expected['prompt'],observed['prompt']))
            return bool(form_reset or not truncated)
    return bool(form_reset and 'run' in expected and 'run' in observed
                and expected['run']!=observed['run'])


def marker_matches(expected, observed):
    expected,observed=dict(expected or ()),dict(observed or ())
    if 'prompt' in expected:
        return observed.get('prompt')==expected['prompt']
    return bool(expected and expected.items()<=observed.items())


def button_region(image, text_box, *, padding=None):
    """Find the enclosing button border; coordinates never come from a fixed page."""
    x,y,w,h=map(int,text_box)
    pad=max(8,round(h*1.3)) if padding is None else padding
    left,top=max(0,x-pad),max(0,y-pad)
    right,bottom=min(image.shape[1],x+w+pad),min(image.shape[0],y+h+pad)
    crop=image[top:bottom,left:right]
    edges=cv2.Canny(crop,8,30)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    filled=(((hsv[:,:,1]>70)&(hsv[:,:,2]>100))|(hsv[:,:,2]<80)|
            ((hsv[:,:,1]<35)&(hsv[:,:,2]>=145)&(hsv[:,:,2]<240))).astype(np.uint8)*255
    filled=cv2.morphologyEx(filled,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    fill_contours,_=cv2.findContours(filled,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    contours=list(contours)+list(fill_contours)
    candidates=[]
    for contour in contours:
        bx,by,bw,bh=cv2.boundingRect(contour)
        # A contour cut by the search crop can include the neighboring selected
        # button. It is not a complete enclosing border for this option.
        if bx<=0 or by<=0 or bx+bw>=crop.shape[1] or by+bh>=crop.shape[0]: continue
        bx+=left;by+=top
        if bx<=x+1 and by<=y and bx+bw>=x+w-1 and by+bh>=y+h and bw>=w+3 and bh>=h+4:
            candidates.append((bx,by,bw,bh))
    return min(candidates,key=lambda b:b[2]*b[3]) if candidates else None


def selected_state(image, options):
    evidence={}
    for name,text_box in options.items():
        border=button_region(image,text_box)
        if border is None:
            tx,ty,tw,th=map(int,text_box)
            pad=max(5,round(th*.4))
            if tx-pad<0 or ty-pad<0 or tx+tw+pad>=image.shape[1] or ty+th+pad>=image.shape[0]:
                evidence[name]={'state':'unknown'};continue
            border=(tx-pad,ty-pad,tw+pad*2,th+pad*2)
        x,y,w,h=border
        inset=max(2,round(h*.1))
        crop=image[y+inset:y+h-inset,x+inset:x+w-inset]
        mask=np.ones(crop.shape[:2],np.uint8)
        tx,ty,tw,th=text_box
        a,b=max(0,tx-x-inset-1),max(0,ty-y-inset-1)
        mask[b:min(crop.shape[0],ty+th-y-inset+1),a:min(crop.shape[1],tx+tw-x-inset+1)]=0
        pixels=crop[mask.astype(bool)]
        if len(pixels)<8 or np.count_nonzero(mask)<crop.shape[0]*crop.shape[1]*.25:
            whole=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
            broad_color=float(np.mean(whole[:,:,1]>70))
            broad_dark=float(np.mean(whole[:,:,2]<145))
            broad_gray=float(np.mean((whole[:,:,1]<35)&(whole[:,:,2]>=145)&(whole[:,:,2]<243)))
            white=float(np.mean((whole[:,:,1]<12)&(whole[:,:,2]>=243)))
            # Compressed selected gray buttons retain a thin white rim (10.6%
            # in the saved live failure). Broad gray >75% plus <15% white
            # distinguishes that rim from an unselected white surface.
            filled=broad_color>.65 or broad_dark>.75 or broad_gray>.75 and white<.15
            # Wide OCR text boxes can cover every non-text sample. In that
            # case a clearly white button is still positively unselected,
            # not unknown merely because the outside-text mask is empty.
            clear=(white>.55 and broad_color<.2 and broad_dark<.2 or
                   white>.45 and broad_color<.12 and broad_dark<.12 and broad_gray<.25)
            evidence[name]={'state':'selected' if filled else 'clear' if clear else 'unknown','button_box':border,
                'surface_fill_fraction':broad_color,'surface_dark_fraction':broad_dark,
                'surface_gray_fraction':broad_gray,'surface_white_fraction':white}
            continue
        hsv=cv2.cvtColor(pixels.reshape(-1,1,3),cv2.COLOR_BGR2HSV).reshape(-1,3)
        fill=float(np.mean(hsv[:,1]>70))
        dark=float(np.mean(hsv[:,2]<145))
        tint=float(np.mean(hsv[:,1]>12))
        neutral=float(np.mean((hsv[:,1]<35)&(hsv[:,2]>=145)&(hsv[:,2]<240)))
        whole=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        # Remote compression gives a white surface a slight pastel tint.
        # Separate bright neutral surface from the selected gray fill (<243)
        # rather than requiring nearly exact RGB white outside text.
        white=float(np.mean((whole[:,:,1]<12)&(whole[:,:,2]>=243)))
        neutral_surface=float(np.mean((whole[:,:,1]<35)&(whole[:,:,2]>=145)&(whole[:,:,2]<243)))
        # A nearly button-wide OCR box can mask all interior background and
        # leave only antialiased border pixels. In that case require a broad
        # neutral fill across the actual enclosed surface and almost no white.
        surface_gray=(neutral_surface>.75 and white<.15
                      and np.count_nonzero(mask)<crop.shape[0]*crop.shape[1]*.25)
        # Colored text and outlines alone are insufficient: require broad fill
        # outside the OCR text box, or a dark filled button.
        bright_empty=(white>.45 and float(np.mean(whole[:,:,1]>70))<.12
                      and float(np.mean(whole[:,:,2]<145))<.12 and neutral_surface<.25)
        state='selected' if fill>.65 or dark>.75 or neutral>.7 or surface_gray else 'clear' if white>.55 or bright_empty or fill<.12 and dark<.12 and tint<.2 and neutral<.2 else 'unknown'
        evidence[name]={'state':state,'button_box':border,'fill_fraction':fill,'dark_fraction':dark,'tint_fraction':tint,'neutral_fraction':neutral,'neutral_surface_fraction':neutral_surface}
    selected=[name for name,item in evidence.items() if item['state']=='selected']
    unknown=any(item['state']=='unknown' for item in evidence.values())
    if len(selected)==1 and not unknown: return selected[0],'selected',evidence
    if not selected and not unknown: return None,'none',evidence
    return None,'ambiguous',evidence


def submit_enabled(image,boxes):
    for x,y,w,h in boxes:
        border=button_region(image,(x,y,w,h),padding=max(30,h*3))
        if border is not None:
            bx,by,bw,bh=border
            inner=image[by+2:by+bh-2,bx+2:bx+bw-2]
            if inner.size:
                hsv=cv2.cvtColor(inner,cv2.COLOR_BGR2HSV)
                if float(np.mean((hsv[:,:,2]<100)|((hsv[:,:,1]>45)&(hsv[:,:,2]<235))))>.75:
                    return True
        # OCR glyph boxes can nearly fill the button height. A larger ring
        # crosses its border into the white footer (observed 69.7% dark on
        # an enabled Submit). Sample the immediate background of the label.
        pad=max(3,round(h*.18))
        if x-pad<0 or y-pad<0 or x+w+pad>image.shape[1] or y+h+pad>image.shape[0]: continue
        crop=image[y-pad:y+h+pad,x-pad:x+w+pad]
        mask=np.ones(crop.shape[:2],bool);mask[pad:pad+h,pad:pad+w]=False
        pixels=crop[mask]
        hsv=cv2.cvtColor(pixels.reshape(-1,1,3),cv2.COLOR_BGR2HSV).reshape(-1,3)
        if float(np.mean((hsv[:,2]<70)|((hsv[:,1]>45)&(hsv[:,2]<235))))>.7: return True
    return False


def refresh_submit_boxes(detector,image,boxes):
    """Rationale counters can move Submit; reread only its nearby footer."""
    if len(boxes)!=1 or submit_enabled(image,boxes):return boxes
    x,y,w,h=map(int,boxes[0])
    left,top=max(0,x-100),max(0,y-80)
    right,bottom=min(image.shape[1],x+w+100),min(image.shape[0],y+h+80)
    lines=detector.ui_lines(image[top:bottom,left:right],max_aspect=120)
    found=[]
    for quad,text,score in lines:
        if score<.85 or re.sub('[^a-z]','',text.lower()) not in ('submit','submitvote','subrnitvote','submitrating','submitratings'):continue
        points=np.asarray(quad)+[left,top]
        a,b=points.min(axis=0);c,d=points.max(axis=0)
        box=(int(a),int(b),int(c-a),int(d-b))
        if abs((a+c)/2-(x+w/2))>40 or abs((b+d)/2-(y+h/2))>80:continue
        # This local crop reads Submit as Subrnit (m -> rn). The
        # complete enclosing button must still be visible; do not infer it.
        if button_region(image,box,padding=max(100,box[3]*3)) is not None:found.append(box)
    return found if len(found)==1 else boxes


def option_name(text):
    # Observed white B glyph on the orange conversation button reads as 8.
    # Admit only the complete button label, never an isolated digit.
    if re.fullmatch(r'\s*Conversation\s*8\s*',text,re.I):return 'Response B'
    # Observed on the orange Elo button in the Nov 21 failed fill frame.
    if re.fullmatch(r"\s*Response\s*'?8\s*",text,re.I):return 'Response B'
    normalized = re.sub(r'[^a-z]', '', text.lower())
    return {'responsea': 'Response A', 'responseb': 'Response B', 'bothgood': 'Both Good',
            # Actual GPU OCR of the saved enclosed four-option card.
            'botgood':'Both Good',
            # Compressed white text on a selected button repeatedly reads s
            # as g. Keep the complete label and literal A/B; never infer a
            # missing option or reuse a previous button's coordinates.
            'respongea': 'Response A', 'respongeb': 'Response B',
            'rosponsea': 'Response A',
            'rosponseb': 'Response B',
            'resporsea': 'Response A',
            'resporseb': 'Response B',
            'rasponsea': 'Response A',
            # Nov 24: two enlarged reads of the orange button agree on this
            # spelling, including the literal B. Do not map a final E to B.
            'reeponeeb': 'Response B',
            'reeponceb': 'Response B',
            'conversationa':'Response A','conversationb':'Response B',
            'humanrecording':'Human recording','aigenerated':'AI-generated','algenerated':'AI-generated',
            # Observed on the unchanged four-option Elo card: the B glyph
            # in Both Bad is read as E. Keep this exact alias, no fuzzy labels.
            'bothbad': 'Both Bad', 'bothead': 'Both Bad', 'na': 'N/A'}.get(normalized)


def dimensions_from_lines(lines, shape, *, include_unrecognized=False):
    items = []
    for quad, text, confidence in lines:
        if confidence < .75: continue
        q = np.asarray(quad)
        x, y = q.min(axis=0); right, bottom = q.max(axis=0)
        items.append({'text': text.strip(), 'box': (int(x), int(y), int(right-x), int(bottom-y)), 'option': option_name(text)})
    options = sorted([row for row in items if row['option']], key=lambda row: row['box'][1])
    groups = []
    for row in options:
        cy = row['box'][1]+row['box'][3]/2
        for group in groups:
            if abs(cy-group[0]['box'][1]-group[0]['box'][3]/2) <= max(6, row['box'][3]):
                group.append(row); break
        else: groups.append([row])
    dimensions = []
    for group in groups:
        names = {row['option'] for row in group}
        if not ({'Response A','Response B'}<=names or {'Human recording','AI-generated'}<=names): continue
        left = min(row['box'][0] for row in group)
        cy = sum(row['box'][1]+row['box'][3]/2 for row in group)/len(group)
        labels = [row for row in items if not row['option'] and row['box'][0]+row['box'][2] < left
                  and abs(row['box'][1]+row['box'][3]/2-cy) < max(8, row['box'][3]*1.3)
                  and 'rate the' not in row['text'].lower()]
        candidates=labels
        labels=[row for row in labels if dimension_key(row['text'].rstrip(' *✓✔ ')) in ('quality','speaker','pronunciation','naturalness','overall','instruction_following','responsiveness','human_a','human_b')]
        if not labels and include_unrecognized:
            labels=[row for row in candidates if 2<=len(row['text'])<=90
                    and len(row['text'].split())<=10 and not re.search(r'[.!?]',row['text'])
                    and re.sub('[^a-z]','',row['text'].lower()) not in ('quickreplay','quickreolay','input')]
        if not labels: continue
        label = min(labels, key=lambda row: abs(row['box'][1]+row['box'][3]/2-cy))
        descriptions = [row['text'] for row in items if not row['option']
                        and row['box'][0] < left and row['box'][1] > label['box'][1]+label['box'][3]
                        and abs(row['box'][0]-label['box'][0]) < max(20, label['box'][3]*4)
                        and row['box'][1] < label['box'][1]+label['box'][3]*3]
        key=dimension_key(label['text'])
        if key is None:
            key='unrecognized:'+re.sub('[^a-z0-9]+','_',label['text'].lower()).strip('_')
        expected={'Human recording','AI-generated'} if key in ('human_a','human_b') else {'Response A','Response B'}
        if not expected<=names: continue
        dimensions.append({'name': label['text'].rstrip(' *'), 'key':key, 'description': ' '.join(descriptions),
                           'label_box': label['box'], 'options': {row['option']: row['box'] for row in group}})
    for label in items:
        if dimension_key(label['text'])!='factor': continue
        x,y,w,h=label['box']
        choices=[item for item in items if dimension_key(item['text']) in ('quality','speaker','pronunciation','naturalness')
                 and y+h<item['box'][1]<y+h*8 and item['box'][0]>=x-5]
        if len({dimension_key(item['text']) for item in choices})>=2:
            dimensions.append({'name':label['text'].rstrip(' *'),'key':'factor','description':'',
                'label_box':label['box'],'options':{item['text']:item['box'] for item in choices}})
    return dimensions


def enclosed_form_boxes(image, *, min_height_ratio=.15):
    height,width=image.shape[:2]
    contours,_=cv2.findContours(cv2.Canny(image,8,30),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    import os
    if os.environ.get('AUTOHELPER_WORKFLOW_V2') == '1':
        from v2_geometry import contour_bounds
        forms=[contour_bounds(c) for c in contours]
    else:
        forms=[cv2.boundingRect(c) for c in contours]
    result=[]
    for box in forms:
        x,y,w,h=box
        if not (width*.6<w<width*.95 and h>height*min_height_ratio and y>height*.15
                and x>0 and x+w<width-1 and y+h<height-1):continue
        def duplicate(old):
            ox,oy,ow,oh=old
            overlap=max(0,min(x+w,ox+ow)-max(x,ox))*max(0,min(y+h,oy+oh)-max(y,oy))
            return overlap/max(1,w*h+ow*oh-overlap)>.94
        if not any(duplicate(old) for old in result):result.append(box)
    return result


def selected_button_lines(detector,image):
    """Read white glyphs directly from actual filled-button contours."""
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    fill=(((hsv[:,:,1]>90)&(hsv[:,:,2]>80))|(hsv[:,:,2]<75)).astype(np.uint8)*255
    contours,_=cv2.findContours(fill,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    lines=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if not (45<=w<=image.shape[1]*.32 and 16<=h<=65 and y>image.shape[0]*.15):continue
        if cv2.contourArea(contour)<w*h*.65:continue
        crop=image[y:y+h,x:x+w]
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        text=np.clip((255-gray.astype(float))*255/max(1,255-float(np.median(gray))),0,255).astype(np.uint8)
        text[:2]=255;text[-2:]=255;text[:,:2]=255;text[:,-2:]=255
        ink=np.argwhere(text<128)
        if len(ink)<8:continue
        padded=cv2.copyMakeBorder(text,3,3,3,3,cv2.BORDER_CONSTANT,value=255)
        result,_=detector.ocr.text_rec([cv2.cvtColor(padded,cv2.COLOR_GRAY2BGR)])
        if not result:continue
        value,score=result[0][:2]
        normalized=re.sub('[^a-z]','',value.lower())
        if score<.8 or (option_name(value) is None and normalized not in ('naturalness','audioandrecordingquality',
            'personalikenessspeakersimilarity','pronunciationfaithfulness')):continue
        top,left=ink.min(axis=0);bottom,right=ink.max(axis=0)
        quad=np.array([[x+left,y+top],[x+right+1,y+top],[x+right+1,y+bottom+1],[x+left,y+bottom+1]])
        lines.append((quad,value,float(score)))
    return lines


def read_rating_screen(detector, image, *, _focused=False):
    if not _focused and getattr(detector,'focused_form_ocr',False) is True:
        forms=enclosed_form_boxes(image)
        if len(forms)==1:
            x,y,w,h=forms[0]
            # Keep native canvas geometry; only blank unrelated paragraphs.
            # Accept this pass only when the complete bordered form, every
            # dimension, factor options and Submit are independently read.
            focused=np.full_like(image,255)
            left=max(0,x-12);right=min(image.shape[1],x+w+12)
            focused[max(0,y-36):,left:right]=image[max(0,y-36):,left:right]
            # Preserve the current header/IDs when they remain in view so a
            # page change during navigation still blocks the old model votes.
            focused[:y,round(image.shape[1]*.62):]=image[:y,round(image.shape[1]*.62):]
            result=read_rating_screen(detector,focused,_focused=True)
            if result.get('form_schema'):
                for row in result['rows']:
                    selected,state,evidence=selected_state(image,row['options'])
                    row.update(selected=selected,selection_state=state,selection_evidence=evidence)
                result['submit_enabled']=submit_enabled(image,result['submit_boxes'])
                return result
    # A visible, enclosed wide form supplies a screenshot-derived crop. Never
    # infer option positions from it; row labels/options still require OCR.
    # Keep the native frame context as well as its pixels. Cropping at an
    # approximate form border changed OCR grouping and intermittently lost
    # entire selected rows (overall/naturalness) on live remote frames.
    top=0
    crop=image
    # Remote UI text is already small. Downsampling drops white text on the
    # selected factor/overall buttons and makes completed rows look empty.
    scale = max(1., min(1.5, 1600/image.shape[1]))
    scaled=cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if getattr(detector,'fast_ui_ocr',False) is True:
        lines=detector.rating_lines(scaled)
    else:
        lines,_=detector.ocr(scaled,use_cls=False)
    lines = [(np.asarray(q)/scale+np.array([0,max(0,top)]), text, score) for q, text, score in (lines or [])]
    if getattr(detector,'fast_ui_ocr',False) is True:
        for quad,text,score in selected_button_lines(detector,image):
            center=quad.mean(axis=0)
            if not any(re.sub('[^a-z]','',old.lower())==re.sub('[^a-z]','',text.lower()) and
                       np.linalg.norm(np.asarray(q).mean(axis=0)-center)<20 for q,old,_ in lines):
                lines.append((quad,text,score))
    dimensions = dimensions_from_lines(lines, image.shape)
    # On the inline-rationale form a white-on-blue selected A can hide one
    # option from page OCR. Recover the actual control borders before treating
    # this as an empty page and scrolling away from the required text field.
    if (not dimensions and any(dimension_key(t)=='overall' and s>=.85 for _,t,s in lines)
            and any(is_overall_rationale_heading(t)
                    and s>=.8 for _,t,s in lines)):
        dimensions=inline_overall_options(detector,image,lines)
        if not dimensions:dimensions=refine_rating_options(detector,image,[],['overall'])
    unrecognized=[row for row in dimensions_from_lines(lines,image.shape,include_unrecognized=True)
                  if row['key'].startswith('unrecognized:')]
    # A compressed B can read as D. Re-read the actual compact form at two
    # scales and require agreement; never remap the letter D to a guessed B.
    visible_labels={dimension_key(text) for _,text,score in lines if score>=.85}
    if {'naturalness','overall'}<=visible_labels and not {'naturalness','overall'}<={r['key'] for r in dimensions}:
        dimensions=refine_rating_options(detector,image,dimensions,['naturalness','overall'])
    submit_boxes=[];guard_boxes=[]
    for q,text,score in lines:
        if question_marker([(q,text,score)]):
            x,y=np.asarray(q).min(axis=0);right,bottom=np.asarray(q).max(axis=0)
            guard_boxes.append((int(x),int(y),int(right-x),int(bottom-y)))
        if re.sub(r'[^a-z]','',text.lower()) in ('submit','submitvote','submitrating','submitratings') and score>=.85:
            q=np.asarray(q);x,y=q.min(axis=0);right,bottom=q.max(axis=0)
            submit_boxes.append((int(x),int(y),int(right-x),int(bottom-y)))
    for row in dimensions:
        selected,state,evidence=selected_state(image,row['options'])
        row.update(selected=selected,selection_state=state,selection_evidence=evidence)
    # Fast control OCR deliberately skips long prose. The narrator declaration
    # is needed to distinguish this four-row variant from a missed fifth row.
    if {r['key'] for r in dimensions}=={'naturalness','overall','human_a','human_b'}:
        top_row=min(r['label_box'][1] for r in dimensions)
        heading=image[max(0,int(top_row)-160):int(top_row),:]
        if heading.size:
            declaration,_=detector.ocr(heading,use_cls=False)
            lines.extend((np.asarray(q)+[0,max(0,int(top_row)-160)],t,s) for q,t,s in declaration or []
                         if s>=.85 and 'single' in t.lower() and 'narrator' in t.lower())
    schema=complete_form_schema(image,dimensions,submit_boxes,lines)
    if (schema is None and len(dimensions)==1 and dimensions[0]['key']=='overall'
            and len(submit_boxes)==1
            and {judgment_name(t) for t in dimensions[0]['options']}=={'A','B'}
            and any('ratetheresponses' in re.sub('[^a-z]','',t.lower()) for _,t,s in lines if s>=.8)):
        # A tiny minimum may read 5D. Re-read its actual heading/field pixels
        # through the writer's multi-scale limit checks, never guess D=0.
        from conversation_rationale import locate
        try:field=locate(lines,image,detector)
        except RuntimeError:field=None
        if field is not None:
            schema={'required_keys':['overall'],'factor_keys':[],
                    'option_values':{'overall':['A','B']},'rationale_required':True,
                    'basis':'overall_preference_with_rationale'}
    if schema is None and not _focused and 'factor' in visible_labels:
        compact=read_compact_vote_form(detector,image)
        if compact is not None:
            dimensions,submit_boxes,schema=compact
            dimensions=refresh_selections(image,dimensions)
    return {'rows':dimensions,'unrecognized_rows':unrecognized,'submit_boxes':submit_boxes,'submit_enabled':submit_enabled(image,submit_boxes),
            'question_marker':question_marker(lines),'guard_boxes':guard_boxes,'form_schema':schema,
            'single_narrator':bool(re.search(r'\bsingle\s+narrator\s+voice\b',
                ' '.join(text.lower() for _,text,score in lines if score>=.85)))}


def read_compact_vote_form(detector,image):
    """Reread small controls on the enclosed six-row Submit Vote form."""
    forms=enclosed_form_boxes(image)
    if len(forms)!=1:return None
    x,y,w,h=forms[0]
    footer=min(image.shape[0],y+h+max(24,h//6))
    rows={};submit_box=None
    required={'quality','speaker','pronunciation','naturalness','overall','factor'}
    expected={'Response A','Response B'}
    for scale in (1.5,2.5):
        crop=cv2.resize(image[y:footer,x:x+w],None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        result,_=detector.ocr(crop,use_cls=False)
        lines=[(np.asarray(q)/scale+[x,y],text,score) for q,text,score in result or []]
        decoded=dimensions_from_lines(lines,image.shape)
        if len({row['key'] for row in decoded})!=len(decoded):return None
        for row in decoded:
            key=row['key']
            options=set(row['options'])
            if key in ('quality','speaker','pronunciation'):
                allowed=expected|{'Both Good','Both Bad'}
                if key=='speaker':allowed=allowed|{'N/A'}
                if options!=allowed:continue
            elif key in ('naturalness','overall') and options!=expected:continue
            rows.setdefault(key,row)
        votes=[]
        for q,text,score in lines:
            if re.sub('[^a-z]','',text.lower())=='submitvote' and score>=.85:
                left,top=q.min(axis=0);right,bottom=q.max(axis=0)
                if top>=y+h:votes.append((int(left),int(top),int(right-left),int(bottom-top)))
        if len(votes)>1:return None
        if votes:
            if submit_box is not None and max(abs(a-b) for a,b in zip(submit_box,votes[0]))>5:return None
            submit_box=votes[0]
        if rows.keys()==required and submit_box:
            boxes=[submit_box]
            dimensions=sorted(rows.values(),key=lambda row:row['label_box'][1])
            schema=complete_form_schema(image,dimensions,boxes,lines)
            if schema:return dimensions,boxes,schema
    return None


def inline_overall_options(detector,image,lines):
    """Decode the actual tiny bordered choices without rescanning paragraphs."""
    anchors=[(np.asarray(q),t) for q,t,s in lines if s>=.85 and dimension_key(t)=='overall']
    if len(anchors)!=1:return []
    q,text=anchors[0];lx,ly=q.min(axis=0);right,bottom=q.max(axis=0);lh=bottom-ly
    top=max(0,int(ly-lh));stop=min(image.shape[0],int(bottom+lh))
    band=image[top:stop]
    contours,_=cv2.findContours(cv2.Canny(band,8,30),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    options={}
    for x,y,w,h in sorted(set(cv2.boundingRect(c) for c in contours)):
        y+=top
        if not (x>right and 45<=w<=image.shape[1]*.12 and 18<=h<=45
                and abs(y+h/2-(ly+bottom)/2)<=max(10,lh)):continue
        if any(abs(x-b[0])<8 and abs(y-b[1])<8 for b in options.values()):continue
        crop=image[y+3:y+h-3,x+3:x+w-3]
        votes=[]
        for scale in (3,4):
            decoded,_=detector.ocr(cv2.resize(crop,None,fx=scale,fy=scale,
                interpolation=cv2.INTER_CUBIC),use_det=False,use_cls=False)
            names={option_name(t) for t,s in decoded or [] if s>=.8 and option_name(t)}
            votes.append(next(iter(names)) if len(names)==1 else None)
        if votes[0] and votes[0]==votes[1]:options[votes[0]]=(x+5,y+5,w-10,h-10)
        elif callable(getattr(detector,'ui_lines',None)):
            # Recognition-only crops lose this faint label. Let text detection
            # trim the native bordered control at two scales. The observed
            # transposition in RseponseB is local to this exact button label;
            # the final A/B letter must be read, never inferred from position.
            left,upper=max(0,x-5),max(0,y-5)
            detail=image[upper:y+h+5,left:x+w+5]
            scans=[]
            for scale in (3,4):
                found=[]
                for quad,value,confidence in detector.ui_lines(cv2.resize(detail,None,fx=scale,fy=scale,
                        interpolation=cv2.INTER_CUBIC),max_aspect=24):
                    if confidence<.75:continue
                    name=option_name(value)
                    if name is None:name={'rseponsea':'Response A','rseponseb':'Response B'}.get(re.sub('[^a-z]','',value.lower()))
                    if name not in ('Response A','Response B'):continue
                    points=np.asarray(quad)/scale+[left,upper]
                    a,b=points.min(axis=0);c,d=points.max(axis=0)
                    if not(x<=a<c<=x+w and y<=b<d<=y+h):continue
                    found.append((name,(int(a),int(b),int(c-a),int(d-b))))
                scans.append(found)
            if (all(len(scan)==1 for scan in scans) and scans[0][0][0]==scans[1][0][0]
                    and max(abs(a-b) for a,b in zip(scans[0][0][1],scans[1][0][1]))<=5):
                name,box=scans[0][0]
                options[name]=box
    if set(options)!={'Response A','Response B'}:return []
    selected,state,evidence=selected_state(image,options)
    return [{'name':text,'key':'overall','description':'',
             'label_box':(int(lx),int(ly),int(right-lx),int(lh)), 'options':options,
             'selected':selected,'selection_state':state,'selection_evidence':evidence}]


def refine_rating_options(detector,image,rows,missing):
    """Re-read a bounded row at two scales; retain only agreed option boxes."""
    rows=list(rows);recovered=set()
    absent=set(missing)-{row['key'] for row in rows}-{'factor'}
    # A row with a missing option is omitted by dimensions_from_lines. The
    # old targeted pass iterated only retained rows, so it could never recover
    # that very omission. Re-read the actual enclosed form and require two
    # independently scaled scans to agree on both labels and A/B controls.
    forms=enclosed_form_boxes(image) if absent else []
    if len(forms)==1:
        x,y,w,h=forms[0];scans=[]
        for scale in ((2,3) if h<image.shape[0]*.25 else (1.5,2)):
            crop=cv2.resize(image[y:y+h,x:x+w],None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            lines,_=detector.ocr(crop,use_cls=False)
            mapped=[(np.asarray(q)/scale+np.array([x,y]),text,score) for q,text,score in lines or []]
            scans.append(dimensions_from_lines(mapped,image.shape))
        for key in sorted(absent):
            matches=[[r for r in scan if r['key']==key] for scan in scans]
            if not all(len(values)==1 for values in matches):continue
            first,second=(values[0] for values in matches)
            if max(abs(a-b) for a,b in zip(first['label_box'],second['label_box']))>5:continue
            options={name:box for name,box in first['options'].items() if name in second['options']
                     and max(abs(a-b) for a,b in zip(box,second['options'][name]))<=5}
            if not {'Response A','Response B'}<=options.keys():continue
            selected,state,evidence=selected_state(image,options)
            rows.append({**first,'options':options,'selected':selected,'selection_state':state,'selection_evidence':evidence})
            recovered.add(key)
    # A full-form scan can repeatedly omit the same tiny button. Read the
    # actual bordered controls individually, anchored to visible row labels.
    absent=set(missing)-{row['key'] for row in rows}-{'factor'}
    if absent and callable(getattr(detector,'ocr',None)):
        lines,_=detector.ocr(image,use_cls=False)
        anchors=[]
        for q,text,score in lines or []:
            key=dimension_key(text)
            if score>=.85 and key in absent:
                q=np.asarray(q);a,b=q.min(axis=0);c,d=q.max(axis=0)
                anchors.append((key,text,(int(a),int(b),int(c-a),int(d-b))))
        contours,_=cv2.findContours(cv2.Canny(image,8,30),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        boxes=sorted(set(cv2.boundingRect(c) for c in contours))
        for key,text,label in anchors:
            lx,ly,lw,lh=label;options={}
            for x,y,w,h in boxes:
                if not (x>lx+lw and 35<=w<=image.shape[1]*.12 and 18<=h<=45
                        and abs(y+h/2-ly-lh/2)<=max(10,lh)):
                    continue
                for pad in (3,4):
                    crop=image[y+pad:y+h-pad,x+pad:x+w-pad]
                    votes=[]
                    for scale in (2,3):
                        values,_=detector.ocr(cv2.resize(crop,None,fx=scale,fy=scale,
                            interpolation=cv2.INTER_CUBIC),use_det=False,use_cls=False)
                        names={option_name(t) for t,s in values or [] if s>=.8 and option_name(t)}
                        votes.append(next(iter(names)) if len(names)==1 else None)
                    if votes[0] and votes[0]==votes[1]:
                        options.setdefault(votes[0],(x+pad,y+pad,w-pad*2,h-pad*2));break
            if {'Response A','Response B'}<=options.keys():
                selected,state,evidence=selected_state(image,options)
                rows.append({'name':text,'key':key,'description':'','label_box':label,
                    'options':options,'selected':selected,'selection_state':state,'selection_evidence':evidence})
                recovered.add(key)
    refined=[]
    for row in rows:
        if row['key'] not in missing or row['key']=='factor' or row['key'] in recovered:
            refined.append(row);continue
        x,y,w,h=row['label_box']
        cy=y+h/2
        centers=[r['label_box'][1]+r['label_box'][3]/2 for r in rows if r is not row]
        radius=min([abs(c-cy)/2 for c in centers]+[h*2])
        top=max(0,int(cy-radius));bottom=min(image.shape[0],int(cy+radius))
        scans=[]
        for scale in (2,3):
            crop=cv2.resize(image[top:bottom],None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            lines,_=detector.ocr(crop,use_cls=False)
            mapped=[(np.asarray(q)/scale+np.array([0,top]),text,score) for q,text,score in lines or []]
            candidates=[r for r in dimensions_from_lines(mapped,image.shape) if r['key']==row['key']]
            scans.append(candidates[0]['options'] if len(candidates)==1 else {})
        options=dict(row['options'])
        for name,box in scans[0].items():
            other=scans[1].get(name)
            if other and max(abs(a-b) for a,b in zip(box,other))<=5:
                options[name]=box
        selected,state,evidence=selected_state(image,options)
        refined.append({**row,'options':options,'selected':selected,'selection_state':state,'selection_evidence':evidence})
    return refined


def complete_form_schema(image,rows,submit_boxes,lines):
    """Recognize complete supported forms; never infer absence from a crop."""
    keys={row['key'] for row in rows}
    if keys=={'overall'} and len(rows)==1 and len(submit_boxes)==1:
        from conversation_form import rationale_minimum
        text=' '.join(t for _,t,s in lines if s>=.8)
        compact=re.sub('[^a-z]','',text.lower())
        if ('ratetheresponses' in compact and is_overall_rationale_heading(compact)
                and rationale_minimum(text)==50
                and {judgment_name(t) for t in rows[0]['options']}=={'A','B'}):
            return {'required_keys':['overall'],'factor_keys':[],
                    'option_values':{'overall':['A','B']},
                    'rationale_required':True,'basis':'overall_preference_with_rationale'}
    base={'quality','pronunciation','naturalness','overall','factor'}
    pair={'naturalness','overall'}
    persona=keys=={'speaker'}
    style_form=({'instruction_following','naturalness','overall'}<=keys
                and keys<={'instruction_following','quality','speaker','pronunciation','naturalness','overall'})
    if (keys not in (pair,base,base|{'speaker'}) and not style_form and not persona) or len(rows)!=len(keys) or len(submit_boxes)!=1:return None
    if not any(re.sub('[^a-z]','',text.lower())=='ratetheresponses' and score>=.85 for _,text,score in lines):return None
    factor=next((row for row in rows if row['key']=='factor'),None)
    factors={dimension_key(text) for text in factor['options']} if factor else set()
    if keys==pair or persona:
        # Two forced-choice rows are a separate form, with no factor control.
        if any({judgment_name(text) for text in row['options']}!={'A','B'} for row in rows):return None
    elif not style_form and factors!=keys-{'overall','factor'}:return None
    if style_form and any(not {'A','B'}<={judgment_name(text) for text in row['options']}
                          or not {judgment_name(text) for text in row['options']}<={'A','B','Both Good','Both Bad','不适用'} for row in rows):return None
    ordered=sorted(rows,key=lambda r:r['label_box'][1])
    gaps=np.diff([r['label_box'][1] for r in ordered])
    # An OCR hole leaves a double-height gap. Full form edges plus uniform
    # row spacing distinguish an omitted dimension from an unread label.
    if len(gaps) and (min(gaps)<=0 or max(gaps)>min(gaps)*1.55):return None
    for x,y,w,h in (enclosed_form_boxes(image,min_height_ratio=.08) if persona else enclosed_form_boxes(image)):
        if persona:
            # A single row is complete only in a compact enclosing panel.
            # Reject a crop/large panel that could hide other rating rows.
            row=rows[0];ly=row['label_box'][1];lh=row['label_box'][3]
            bottom=max(by+bh for bx,by,bw,bh in [row['label_box'],*row['options'].values()])
            if ly-y>max(100,lh*7) or y+h-bottom>max(80,lh*5) or h>max(220,lh*16):continue
        if keys==pair:
            # A larger form with unread intervening/trailing labels must not
            # become a two-row form. Bound row spacing and trailing space.
            gap=ordered[1]['label_box'][1]-ordered[0]['label_box'][1]
            last_bottom=max(by+bh for row in rows for bx,by,bw,bh in [row['label_box'],*row['options'].values()])
            if (gap<=0 or y+h-last_bottom>gap*.75 or h>gap*4
                    or ordered[0]['label_box'][1]-y>gap*1.5):continue
        boxes=[r['label_box'] for r in rows]+[box for r in rows for box in r['options'].values()]
        if all(x-3<=bx and y<=by and bx+bw<=x+w+3 and by+bh<=y+h for bx,by,bw,bh in boxes) and submit_boxes[0][1]>=y+h:
            if persona:
                return {'required_keys':['speaker'],'factor_keys':[],
                        'option_values':{'speaker':['A','B']},'basis':'complete_bordered_persona_form'}
            if style_form:
                if len(gaps) and (ordered[0]['label_box'][1]-y>min(gaps)*1.5
                                 or y+h-max(by+bh for bx,by,bw,bh in boxes)>min(gaps)):continue
                return {'required_keys':sorted(keys),'factor_keys':[],
                        'option_values':{r['key']:sorted(judgment_name(t) for t in r['options']) for r in rows},
                        'basis':'complete_bordered_instruction_form'}
            return {'required_keys':sorted(keys),'factor_keys':sorted(factors),'basis':'complete_bordered_form_and_factor_options'}
    return None


def refresh_selections(image,rows):
    refreshed=[]
    for row in rows:
        selected,state,evidence=selected_state(image,row['options'])
        refreshed.append({**row,'selected':selected,'selection_state':state,'selection_evidence':evidence})
    return refreshed


def read_rating_page(detector,image):
    screen=read_rating_screen(detector,image)
    return screen['rows'],bool(screen['submit_boxes'])
