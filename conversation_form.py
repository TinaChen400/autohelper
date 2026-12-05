"""Validated conversation rating forms, driven by explicitly reviewed answers."""
import numpy as np
import cv2
import re
from rating_reader import is_overall_rationale_heading,read_rating_screen, judgment_name, button_region,dimensions_from_lines,refresh_selections

KEYS = ('responsiveness', 'naturalness', 'overall', 'human_a', 'human_b')
NARRATOR_KEYS = KEYS[1:]
OVERALL_KEYS = ('overall',)

class UnrecognizedRatingItems(RuntimeError):
    def __init__(self,rows):
        self.rows=rows
        super().__init__('发现新增评分项，需要补充对应判断：'+'；'.join(row['name'] for row in rows))


def apply_listening_review(result,answers,review):
    """A bound listening preference changes overall, never source identity."""
    if not review or review.get('choice') not in ('A','B','Both Good','Both Bad'):
        return result,answers
    updated={**answers,'overall':review['choice']}
    # Optional, explicitly reviewed interaction dimensions. Recording origin
    # is deliberately excluded and keeps its separate assessment.
    for key,value in review.get('criterion_choices',{}).items():
        if key in ('responsiveness','naturalness') and value in ('A','B','Both Good','Both Bad'):
            updated[key]=value
    judgments={key:dict(value) for key,value in result.get('judgments',{}).items()}
    for key in ('overall','naturalness','responsiveness'):
        if key=='overall' or key in review.get('criterion_choices',{}):
            if key in updated:
                judgments[key]={'judgment':updated[key],'source':'online_agent_review' if
                                review.get('basis')=='agent_online_audio_review' else 'explicit_user_review',
                                'uncertainty':'reviewed_current_question_not_model_qualification'}
    local=review.get('basis') in ('local_delivery_evidence_review','local_five_field_evidence_review')
    if local:
        for key in ('overall',*review.get('criterion_choices',{})):
            judgments[key]={**judgments[key],'source':review['basis'],'uncertainty':'model_evidence_candidate'}
        if review.get('low_confidence_estimate'):
            judgments['overall'].update(uncertainty='low_confidence_estimate',source='user_authorized_soft_preference_v1')
    return ({**result,'judgments':judgments,
             **({'delivery_reviewed_overall':review['choice'],'delivery_review_validation':review['quality_validation']} if local
                else {'user_reviewed_overall':review['choice']}),
             'validated_for_live_auto_submit':False},updated)


def rationale_minimum(text):
    # Dec 03 enclosed-card pixels: only the word "characters" lost its
    # middle strokes. The labelled number 50 is still read literally.
    if re.search(r'rationale\s+for\s+overall\s+preference\s*\(?\s*minimum\s+50\s+charaners\b',text,re.I):return 50
    # Observed on the native Elo minimum label: its small zero repeatedly
    # decodes as D even in enlarged crops. Restrict this alias to the whole
    # explicitly named 50-character limit; never apply it to IDs or timers.
    if re.search(r'minimum\s*5D\s*characters\b',text,re.I):return 50
    # Normalize OCR's O/zero ambiguity only inside an explicitly labelled
    # numeric character limit, and require at least one actual digit.
    match=re.search(r'minimum\s*([0-9Oo]+)\s*[.,]?\s*charact(?:e|a)rs\b',text,re.I)
    if not match or not re.search(r'[0-9]',match.group(1)):return None
    return int(match.group(1).replace('O','0').replace('o','0'))


def bind_rationale_requirements(screen,lines):
    text=' '.join(t for _,t,s in lines if s>=.8)
    compact=re.sub('[^a-z0-9]','',text.lower())
    minimum=rationale_minimum(text)
    if is_overall_rationale_heading(text):
        screen['rationale_required']=True
        screen['rationale_minimum_characters']=minimum
    return screen


def elo_delivery_answers(result, answers):
    """This form excludes sound quality and voice identity from preference."""
    reviewed=result.get('user_reviewed_overall')
    if reviewed in ('A','B','Both Good','Both Bad'):return {'overall':reviewed}
    local=result.get('delivery_reviewed_overall')
    if local in ('A','B','Both Good','Both Bad'):return {'overall':local}
    judgments=result.get('judgments',{})
    natural=judgments.get('naturalness',{}).get('judgment')
    response=judgments.get('responsiveness',{}).get('judgment')
    choice=None
    if (natural in ('A','B') and response in (natural,'Both Good','Unknown')
            and judgments.get('naturalness',{}).get('uncertainty')!='high'):choice=natural
    elif natural=='Both Good' and response in ('A','B','Both Good'):choice=response
    elif natural==response=='Both Bad':choice='Both Bad'
    return {'overall':choice} if choice else {}


def overall_form_answers(result,answers,screen):
    if result.get('reasoning_profile')=='independent_recording_rubrics' and not result.get('delivery_reviewed_overall'):
        # Two separate coarse scores do not establish a paired preference.
        return {}
    if screen.get('preference_scope')=='conversation_overall':
        choice=result.get('user_reviewed_overall') or result.get('judgments',{}).get('overall',{}).get('judgment')
        return {'overall':choice} if choice in ('A','B','Both Good','Both Bad') else {}
    return elo_delivery_answers(result,answers)


def compact_overall_requirements(screen, lines):
    """Recognize the compact Elo form, never a clipped legacy form."""
    text=' '.join(t for _,t,s in lines if s>=.8).lower()
    compact=re.sub(r'[^a-z0-9]','',text)
    return (len(screen['rows'])==1 and screen['rows'][0]['key']=='overall'
            and all(label in compact for label in (
                'comparethetwoconversations','rationaleforoverallpreference'))
            and ('cannotevaluatethispair' in compact or screen.get('complete_overall_card') is not None)
            and rationale_minimum(text)==50
            and not re.search(r'conversational\s+responsiveness|conversational\s+naturalness|human\s*likeness',text))


def overall_only_form(screen,lines):
    return len(screen['submit_boxes'])==1 and compact_overall_requirements(screen,lines)


def reread_overall_submit(detector,image,screen,lines):
    """Read a tiny footer label from enlarged pixels, never guess its text."""
    if screen['submit_boxes'] or not compact_overall_requirements(screen,lines):return False
    height,width=image.shape[:2];top=int(height*.78)
    footer=cv2.resize(image[top:],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    boxes=[]
    for quad,text,score in detector.rating_lines(footer):
        if score<.85 or re.sub('[^a-z]','',text.lower()) not in ('submit','submitratings'):continue
        q=np.asarray(quad)/2+np.array([0,top]);x,y=q.min(axis=0);right,bottom=q.max(axis=0)
        if 0<=x<right<=width and top<=y<bottom<=height:
            boxes.append((int(x),int(y),int(right-x),int(bottom-y)))
    if len(boxes)!=1:return False
    screen['submit_boxes']=boxes
    bind_overall_form(screen,lines)
    from rating_reader import submit_enabled
    screen['submit_enabled']=submit_enabled(image,boxes)
    return True


def bind_overall_form(screen, lines):
    if overall_only_form(screen,lines):
        screen['overall_only']=True
        compact=re.sub('[^a-z0-9]','',' '.join(t.lower() for _,t,s in lines if s>=.8))
        screen['preference_scope']='spoken_delivery' if 'notwhichvoicesyoulikeortheaudioquality' in compact else 'conversation_overall'
        headings=[q for q,t,s in lines if s>=.8 and
                  re.sub(r'[^a-z]','',t.lower())=='comparethetwoconversations']
        if len(headings)==1:
            screen['overall_form_top']=int(np.asarray(headings[0])[:,1].min())-10
    return screen


def automatic_submission_allowed(result,answers,screen,*,allow_candidates=False):
    """Judge completeness against the verified webpage, not a fixed five keys."""
    from v2_policy import enabled
    if enabled():
        from v2_submission import allowed
        if allowed(result,answers,screen,allow_candidates):return True
    if screen.get('overall_only') is True:
        if result.get('delivery_reviewed_overall') and not result.get('delivery_review_validation',{}).get('qualified'):
            reviewed=result.get('overall_delivery_review',{})
            soft=(reviewed.get('protocol')=='user_authorized_soft_preference_v1' and reviewed.get('user_authorized') is True
                  and reviewed.get('low_confidence_estimate') is True
                  and result.get('task_profile',{}).get('allow_low_confidence_preference') is True)
            if not (allow_candidates and reviewed.get('state')=='ready' and (reviewed.get('order_consistent') or soft)
                    and reviewed.get('audio_sha256')==result.get('audio_sha256')
                    and reviewed.get('choice')==answers.get('overall') and reviewed.get('text')):return False
        expected=overall_form_answers(result,answers,screen)
        return bool(allow_candidates and expected and answers==expected
                    and [r['key'] for r in screen['rows']]==list(OVERALL_KEYS))
    five=result.get('five_field_review',{})
    bound_candidate=(allow_candidates and five.get('protocol')=='five_field_audio_evidence_v1'
                     and five.get('state')=='candidate_ready' and five.get('audio_sha256')==result.get('audio_sha256')
                     and five.get('answers')==answers and (five.get('text') or not screen.get('rationale_required'))
                     and all(five.get('reviews',{}).get(k,{}).get('order_consistent') is True
                             for k in ('responsiveness','naturalness','overall','pronunciation') if k in answers)
                     and ('speaker' not in answers or bool(five.get('reference_evidence_sha256'))))
    if screen.get('rationale_required') and result.get('validated_for_live_auto_submit') is not True and not bound_candidate:
        return False
    narrator=(screen.get('single_narrator') is True and
              {r['key'] for r in screen['rows']}==set(NARRATOR_KEYS))
    required=set(screen['dynamic_required_keys']) if screen.get('dynamic_schema_complete') else set(NARRATOR_KEYS if narrator else KEYS)
    if {r['key'] for r in screen['rows']}!=required or not required<=set(answers):return False
    if any(answers[k] not in ({'真人','AI'} if k.startswith('human_') else {'A','B','Both Good','Both Bad'}) for k in required):return False
    if result.get('validated_for_live_auto_submit') is True and result.get('state')=='ready':return True
    if not allow_candidates:return False
    if result.get('state')=='candidate_ready':return True
    # A narrator has no responsiveness question. Its Unknown value must not
    # block four complete, audio-checked answers actually requested on screen.
    return bool(narrator and result.get('state')=='uncertain'
                and result.get('auditory_control_passed') is True
                and all(result.get('judgments',{}).get(k,{}).get('judgment')==answers[k] for k in required))


def matches_schema(screen, keys):
    actual=[r['key'] for r in screen['rows']]
    if screen.get('dynamic_schema_complete'):
        return keys==KEYS or set(keys)==set(actual)
    if screen.get('overall_only') is True and actual==list(OVERALL_KEYS):
        return keys in (KEYS,OVERALL_KEYS)
    return (len(actual)==len(keys) and set(actual)==set(keys)
            and (keys!=NARRATOR_KEYS or screen.get('single_narrator') is True)) or (
        keys==KEYS and actual==list(NARRATOR_KEYS) and screen.get('single_narrator') is True)



def form_roi(image):
    """Find the lower outlined rating card, retaining its footer Submit."""
    height,width=image.shape[:2]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,14,50)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        # A zoomed-out card can be only 40% of the remote desktop width.
        # Exclude the enclosing full-page browser panel: selecting it keeps
        # the live transcript inside the supposedly static rating guard.
        if width*.25<w<width*.85 and h>height*.3 and y>height*.08 and y<height*.65:
            candidates.append((y+h/2,x,y,w,h))
    if not candidates:return None
    _,x,y,w,h=max(candidates)
    left=max(0,x-10);top=max(0,y-10)
    return left,top,min(width,x+w+10)-left,min(height,y+h+110)-top


class RatingCardReader:
    def __init__(self,detector):self.detector=detector
    def __getattr__(self,name):return getattr(self.detector,name)
    def rating_lines(self,image):
        roi=form_roi(image)
        if roi is None:return self.detector.rating_lines(image)
        x,y,w,h=roi
        return [(np.asarray(poly)+np.array([x,y]),text,score)
            for poly,text,score in self.detector.rating_lines(image[y:y+h,x:x+w])]


def control_box(image,box):
    return button_region(image,box,padding=max(40,box[3]*3))


def observed_screen(image,lines,*,complete_overall_card=None):
    """Bind a complete native form from the observation already just read."""
    from rating_reader import question_marker,submit_enabled
    unknown=[row for row in dimensions_from_lines(lines,image.shape,include_unrecognized=True)
             if row['key'].startswith('unrecognized:')]
    if unknown:raise UnrecognizedRatingItems(unknown)
    rows=dimensions_from_lines(lines,image.shape)
    from conversation_schema import KNOWN
    unsupported=[r for r in rows if r['key'] not in set(KNOWN)]
    if unsupported:raise UnrecognizedRatingItems(unsupported)
    submits=[]
    for quad,text,score in lines:
        if score>=.85 and re.sub(r'[^a-z]','',text.lower()) in ('submit','submitratings'):
            q=np.asarray(quad);x,y=q.min(axis=0);right,bottom=q.max(axis=0)
            submits.append((int(x),int(y),int(right-x),int(bottom-y)))
    screen={'rows':rows,'submit_boxes':submits,'guard_boxes':[],
            'question_marker':question_marker(lines),'form_schema':None,
            'single_narrator':bool(re.search(r'\bsingle\s+narrator\s+voice\b',
                ' '.join(text.lower() for _,text,score in lines if score>=.85)))}
    if complete_overall_card is not None:screen['complete_overall_card']=complete_overall_card
    bind_overall_form(screen,lines)
    bind_rationale_requirements(screen,lines)
    bind_dynamic_form(screen,image,lines)
    if not matches_schema(screen,KEYS) or len(submits)!=1:return None
    for row in rows:
        expected=({'真人','AI'} if row['key'].startswith('human_') else {'A','B','Both Good','Both Bad'})
        if screen.get('dynamic_schema_complete') and not row['key'].startswith('human_'):
            if row['key']=='speaker' and {judgment_name(n) for n in row['options']}=={'A','B','Both Good','Both Bad','不适用'}:continue
            if {judgment_name(n) for n in row['options']} in ({'A','B'},{'A','B','Both Good','Both Bad'}):continue
        if len(row['options'])!=len(expected) or {judgment_name(n) for n in row['options']}!=expected:
            return None
    screen['rows']=refresh_selections(image,rows)
    screen['submit_enabled']=submit_enabled(image,submits)
    return screen


def bind_dynamic_form(screen,image,lines):
    """Accept fewer rows only after seeing their whole enclosing panel."""
    from conversation_schema import supported
    rows=screen['rows'];actual=[r['key'] for r in rows]
    if not supported(actual) or len(screen.get('submit_boxes',[]))!=1 or screen.get('unrecognized_rows'):return
    from conversation_schema import SEVEN
    if set(actual)==set(SEVEN):
        if screen.get('rationale_required') is True and screen.get('rationale_minimum_characters')==50:
            screen.update(dynamic_schema_complete=True,dynamic_required_keys=actual)
        return
    if set(actual)==set(KEYS) or screen.get('overall_only'):return
    headings=[np.asarray(q) for q,t,s in lines if s>=.85 and re.sub('[^a-z]','',t.lower()) in ('comparethetwoconversations','ratetheresponses')]
    if len(headings)!=1:return
    boxes=[r['label_box'] for r in rows]+[b for r in rows for b in r['options'].values()]
    hx,hy=headings[0].min(axis=0);hr,hb=headings[0].max(axis=0)
    contours,_=cv2.findContours(cv2.Canny(image,8,30),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if not image.shape[1]*.25<w<image.shape[1]*.98 or h<70:continue
        if x<=1 or y<=1 or x+w>=image.shape[1]-1 or y+h>=image.shape[0]-1:continue
        gray=cv2.cvtColor(image[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
        ink=gray<245
        edges=((ink[:4,:],0),(ink[-4:,:],0),(ink[:,:4],1),(ink[:,-4:],1))
        if any(float(np.mean(np.any(edge,axis=axis)))<.75 for edge,axis in edges):continue
        if not (x<=hx and y<=hy and hr<=x+w and hb<=y+h and screen['submit_boxes'][0][1]>=y+h):continue
        if not all(x<=bx and y<=by and bx+bw<=x+w and by+bh<=y+h for bx,by,bw,bh in boxes):continue
        end=max(by+bh for bx,by,bw,bh in boxes)
        row_y=sorted(r['label_box'][1] for r in rows);gaps=np.diff(row_y)
        if len(gaps) and (min(gaps)<=0 or max(gaps)>min(gaps)*1.8):continue
        if y+h-end>max(130,min(gaps)*1.2 if len(gaps) else 130):continue
        screen.update(dynamic_schema_complete=True,dynamic_required_keys=actual)
        return


def persona_native_option_lines(lines,image):
    """Exact OCR errors from the Nov 27 compressed bottom-row incident."""
    text=re.sub('[^a-z]','',' '.join(t.lower() for _,t,s in lines if s>=.75))
    if 'personalikeness' not in text or 'cannotevaluatethispair' not in text:return lines
    labels=[np.asarray(q) for q,t,s in lines if s>=.9 and re.sub('[^a-z]','',t.lower())=='personalikeness']
    if len(labels)!=1:return lines
    label=labels[0];left,top=label.min(axis=0);right,bottom=label.max(axis=0)
    aliases={'corvorsationa':'Conversation A','cowersations':'Conversation B'}
    replacements={}
    from rating_reader import button_region
    for i,(quad,t,s) in enumerate(lines):
        name=aliases.get(re.sub('[^a-z]','',t.lower()))
        if name is None or s<.75:continue
        q=np.asarray(quad);x,y=q.min(axis=0);r,b=q.max(axis=0)
        if x<=right or abs((y+b)/2-(top+bottom)/2)>max(20,(bottom-top)*1.5):continue
        box=(int(x),int(y),int(r-x),int(b-y))
        replacements[i]=name
    if set(replacements.values())!={'Conversation A','Conversation B'}:return lines
    if len(replacements)!=2:return lines
    # The faint orange B outline can be broken by compression. Require the
    # independently enclosed A button and the two exact observed row labels.
    a=next(i for i,n in replacements.items() if n=='Conversation A')
    q=np.asarray(lines[a][0]);x,y=q.min(axis=0);r,b=q.max(axis=0)
    if button_region(image,(int(x),int(y),int(r-x),int(b-y))) is None:return lines
    return [(q,replacements.get(i,t),s) for i,(q,t,s) in enumerate(lines)]


def checked_screen(detector, image, *, keys=KEYS):
    if keys==KEYS and callable(getattr(detector,'ui_lines',None)):
        from conversation_overall_card import read_complete_card
        complete=read_complete_card(detector,image)
        if complete is not None:return complete
    cached_native=None
    def native_lines():
        nonlocal cached_native
        if cached_native is None:cached_native=persona_native_option_lines(detector.rating_lines(image),image)
        return cached_native
    if keys==('speaker',) and getattr(detector,'fast_ui_ocr',False) is True:
        # This short native label is lost by the generic enlarged form pass.
        # Try its actual pixels first, accepting only a complete single A/B row
        # and one independently read Submit control; otherwise use the old path.
        lines=native_lines()
        native=dimensions_from_lines(lines,image.shape)
        submits=[]
        for quad,text,score in lines:
            if score>=.85 and re.sub(r'[^a-z]','',text.lower()) in ('submit','submitvote','submitrating','submitratings'):
                q=np.asarray(quad);x,y=q.min(axis=0);right,bottom=q.max(axis=0)
                submits.append((int(x),int(y),int(right-x),int(bottom-y)))
        if (len(native)==1 and native[0]['key']=='speaker' and len(submits)==1
                and len(native[0]['options'])==2
                and {judgment_name(n) for n in native[0]['options']}=={'A','B'}):
            from rating_reader import submit_enabled,question_marker
            return {'rows':refresh_selections(image,native),'submit_boxes':submits,
                    'submit_enabled':submit_enabled(image,submits),
                    'question_marker':question_marker(lines),'guard_boxes':[],'form_schema':None}
    reader=RatingCardReader(detector) if hasattr(detector,'rating_lines') else detector
    screen = read_rating_screen(reader, image)
    if len(screen['rows'])==1 and hasattr(detector,'rating_lines'):
        bind_overall_form(screen,native_lines())
    if hasattr(detector,'rating_lines'):
        bind_dynamic_form(screen,image,native_lines())
    rows = screen['rows']
    if reader is not detector and (not matches_schema(screen,keys) or len(screen['submit_boxes'])!=1):
        screen=read_rating_screen(detector,image);rows=screen['rows']
        if len(rows)==1 and hasattr(detector,'rating_lines'):
            bind_overall_form(screen,native_lines())
    if keys==('speaker',) and not rows and hasattr(detector,'rating_lines'):
        # The short Persona label can disappear when the full frame is enlarged.
        # Recover only from its actual native-pixel label and both A/B controls.
        native=dimensions_from_lines(native_lines(),image.shape)
        if len(native)==1 and native[0]['key']=='speaker':
            screen={**screen,'rows':refresh_selections(image,native)}
            rows=screen['rows']
    if keys==KEYS and len(rows)==1 and not screen['submit_boxes'] and hasattr(detector,'rating_lines'):
        reread_overall_submit(detector,image,screen,native_lines())
    if rows and hasattr(detector,'rating_lines'):
        bind_rationale_requirements(screen,native_lines())
        bind_dynamic_form(screen,image,native_lines())
    unknown=screen.get('unrecognized_rows',[])
    from conversation_schema import KNOWN
    unknown+=[r for r in rows if r['key'] not in set(KNOWN)]
    if hasattr(detector,'rating_lines'):
        unknown+= [row for row in dimensions_from_lines(native_lines(),image.shape,include_unrecognized=True)
                   if row['key'].startswith('unrecognized:')]
    if unknown:
        unique={row['key']:row for row in unknown}
        raise UnrecognizedRatingItems(list(unique.values()))
    if not matches_schema(screen,keys) or len(screen['submit_boxes']) != 1:
        raise RuntimeError('请让 Persona Likeness 和 Submit ratings 同时可见。' if keys==('speaker',)
                           else '请让完整评分区及 Submit ratings 同时可见；单项总体评价还需显示理由要求和 Cannot evaluate this pair。')
    for row in rows:
        expected = ({'A','B'} if keys==('speaker',) else
                    {'真人', 'AI'} if row['key'].startswith('human_') else {'A', 'B', 'Both Good', 'Both Bad'})
        if screen.get('dynamic_schema_complete') and not row['key'].startswith('human_'):
            values={judgment_name(n) for n in row['options']}
            if row['key']=='speaker' and values=={'A','B','Both Good','Both Bad','不适用'}:continue
            if values in ({'A','B'},{'A','B','Both Good','Both Bad'}):continue
        if {judgment_name(n) for n in row['options']} != expected or len(row['options'])!=len(expected):
            raise RuntimeError('评分选项识别不完整，请调整网页缩放后重试。')
    return screen


def check_bound(bound, image, screen):
    """Require the bound page's static pixels and every control to stay put."""
    reference, old = bound
    if reference.shape != image.shape:
        raise RuntimeError('页面尺寸变化，请重新绑定本题。')
    mask = np.ones(image.shape[:2], bool)
    if old.get('overall_only') and isinstance(old.get('overall_form_top'),int):
        mask[round(image.shape[0]*.115):old['overall_form_top'],:]=False
    roi=form_roi(reference) if len(old['rows']) in (4,5) else None
    if roi is not None:
        rx,ry,rw,_=roi
        # Playback above the fully visible rating card can keep advancing and
        # auto-scroll its transcript. It is not part of the bound rating form.
        # Keep browser chrome, card heading, labels and all geometry guarded.
        mask[max(0,round(image.shape[0]*.115)):ry,max(0,rx):rx+rw]=False
    for row in old['rows']:
        boxes=[]
        for name, box in row['options'].items():
            x,y,w,h = control_box(reference, box) or box
            boxes.append((x,y,w,h))
            mask[max(0,y-6):y+h+6,max(0,x-6):x+w+6] = False
        # The site's option explanation appears below a hovered choice. It is
        # transient UI, while labels, transcript and control geometry must stay
        # fixed. Exclude only the options column's narrow tooltip strip.
        left=min(b[0] for b in boxes);right=max(b[0]+b[2] for b in boxes)
        bottom=max(b[1]+b[3] for b in boxes)
        mask[bottom:min(image.shape[0],bottom+38),max(0,left-35):min(image.shape[1],right+35)]=False
    for x,y,w,h in old['submit_boxes']:
        mask[max(0,y-15):y+h+15,max(0,x-15):x+w+15] = False
    # Ignore a small pointer footprint, but never page motion or a new transcript.
    difference = np.mean(np.abs(reference.astype(float)-image.astype(float)), axis=2)
    if np.mean(difference[mask] > 25) > .003:
        raise RuntimeError('题目画面已变化，请核对题目并重新绑定；旧答案不会继续回填。')
    for row in screen['rows']:
        previous = next(r for r in old['rows'] if r['key'] == row['key'])
        previous_options={judgment_name(name):box for name,box in previous['options'].items()}
        current_options={judgment_name(name):box for name,box in row['options'].items()}
        if (previous_options.keys()!=current_options.keys() or len(previous_options)!=len(previous['options'])
                or len(current_options)!=len(row['options'])):
            raise RuntimeError('评分控件发生移动，已停止。')
        for name,box in previous_options.items():
            other=current_options[name]
            old_border=control_box(reference,box)
            new_border=control_box(image,other)
            text_moved=max(abs(box[0]+box[2]/2-other[0]-other[2]/2),
                           abs(box[1]+box[3]/2-other[1]-other[3]/2))>4
            if old_border and new_border:
                ax,ay,aw,ah=old_border;bx,by,bw,bh=new_border
                overlap=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
                iou=overlap/max(1,aw*ah+bw*bh-overlap)
                border_moved=(max(abs(ax+aw/2-bx-bw/2),abs(ay+ah/2-by-bh/2))>4 or iou<.65)
                # A faint border's recovered outline can shift with the crop;
                # selected glyphs can also change extent. Reject motion when
                # both independently read locations move. Static-page pixels
                # and fresh complete semantic rows remain mandatory above.
                moved=border_moved and text_moved
            else:
                # White selected text has different OCR glyph extents; compare
                # centers instead of treating antialiasing as button motion.
                moved=text_moved
            if moved:raise RuntimeError(f'评分控件发生移动，已停止。维度={row["key"]}，选项={name}，原框={old_border or box}，现框={new_border or other}')


def fill_with_recovery(detector,snapshot,mouse,bound,answers,before_submit,*,on_recovery=None,**options):
    """Retry remaining empty choices on this verified form, never Submit."""
    submission_started=False
    def commit():
        nonlocal submission_started
        submission_started=True
        before_submit()
    retryable=('选项点击未核验成功，停止提交。','无法确认选中状态，停止回填。',
               '按下前网页选择已变化，保留当前选择。')
    for attempt in range(3):
        try:return fill_and_submit(detector,snapshot,mouse,bound,answers,commit,**options)
        except RuntimeError as exc:
            if submission_started or str(exc) not in retryable or attempt==2:raise
            mouse.wait(.35)
            image=snapshot()
            from remote_ratings import same_layout
            if same_layout(bound[0],image,bound[1]['rows'],bound[1].get('guard_boxes',()),label_limit=6):
                from rating_reader import submit_enabled
                screen={**bound[1],'rows':refresh_selections(image,bound[1]['rows']),
                        'submit_enabled':submit_enabled(image,bound[1]['submit_boxes'])}
            else:screen=checked_screen(detector,image,keys=options.get('keys',KEYS))
            check_bound(bound,image,screen)
            bound=(image,screen)
            if on_recovery:on_recovery('回填反馈暂未确认：保留录音、分析和已选项，重新核对剩余选项 '+str(attempt+1)+'/2。')


def fill_and_submit(detector, snapshot, mouse, bound, answers, before_submit, *, submit=True, allow_partial=False, diagnostics=None,fast=False,keys=KEYS,on_manual_conflict=None,before_ready=None):
    from v2_policy import enabled
    if enabled() and bound and bound[1].get('overall_only'):
        from v2_fill import fill
        return fill(detector,snapshot,mouse,bound,answers,before_submit,submit=submit,before_ready=before_ready,diagnostics=diagnostics)
    from conversation_schema import supported
    if keys==KEYS and bound is not None and bound[1].get('dynamic_schema_complete'):
        keys=tuple(bound[1]['dynamic_required_keys'])
        if isinstance(answers,dict) and set(answers)<=set(KEYS):answers={k:v for k,v in answers.items() if k in keys}
    if keys==KEYS and bound is not None and bound[1].get('overall_only') is True and matches_schema(bound[1],KEYS):
        keys=OVERALL_KEYS
        answers={key:value for key,value in answers.items() if key in keys} if isinstance(answers,dict) else answers
    if keys==KEYS and bound is not None and matches_schema(bound[1],KEYS) and bound[1].get('single_narrator') is True and len(bound[1]['rows'])==4:
        keys=NARRATOR_KEYS
        answers={key:value for key,value in answers.items() if key!='responsiveness'} if isinstance(answers,dict) else answers
    if keys!=('speaker',) and not supported(keys):
        raise ValueError('Unsupported conversation rating schema')
    if not isinstance(answers,dict):raise ValueError('模型结果必须为有效评分字典。')
    if (not set(answers)<=set(keys)
            or (not allow_partial and set(answers)!=set(keys)) or any(
            value not in ({'真人','AI'} if key.startswith('human_') else {'A','B','Both Good','Both Bad'})
            for key,value in answers.items())) and keys!=('speaker',):
        raise ValueError('本题模型结果必须全部完整、有效；不会先回填部分答案。')
    if keys==('speaker',) and (set(answers)!=set(keys) or answers['speaker'] not in ('A','B')):
        raise ValueError('参考声音题只接受单项 Persona Likeness 的 A/B 判断。')
    if submit and allow_partial:
        raise ValueError('部分推荐只能供人工确认，不允许自动提交。')
    def scan():
        image = snapshot()
        try:
            screen=None
            if fast:
                from remote_ratings import same_layout
                from rating_reader import refresh_selections,submit_enabled
                reference,previous=bound
                # Remote video compression shifted unchanged native labels by
                # 4.2–5.1 mean levels on Nov 11. Keep the default strict legacy
                # limit elsewhere; static-page and control geometry checks
                # below still independently reject motion or a changed form.
                if same_layout(reference,image,previous['rows'],previous.get('guard_boxes',()),label_limit=6):
                    screen={**previous,'rows':refresh_selections(image,previous['rows']),
                            'submit_enabled':submit_enabled(image,previous['submit_boxes'])}
            if screen is None:screen = checked_screen(detector, image) if keys==KEYS else checked_screen(detector,image,keys=keys)
            check_bound(bound, image, screen)
        except RuntimeError:
            if diagnostics is not None:
                from pathlib import Path
                cv2.imwrite(str(Path(diagnostics)/'fill_validation_failure.png'),image)
            raise
        return image, screen
    for key in keys:
        if key not in answers:
            continue
        image, screen = scan()
        row = next(r for r in screen['rows'] if r['key'] == key)
        wanted = answers[key]
        if row['selection_state'] == 'selected':
            if judgment_name(row['selected']) != wanted:
                if submit:
                    if on_manual_conflict is None:
                        raise RuntimeError('网页已有不同答案，保留人工选择，请核对后重新绑定。')
                    submit=False
                    on_manual_conflict()
                continue  # In manual mode, the user's choice takes precedence.
            continue
        if row['selection_state'] != 'none':
            raise RuntimeError('无法确认选中状态，停止回填。')
        name = next(n for n in row['options'] if judgment_name(n) == wanted)
        x,y,w,h=row['options'][name]
        revision=getattr(mouse,'interference_count',0)
        class AlreadySelected(RuntimeError):pass
        def still_empty():
            fresh_image,fresh=scan()
            current=next(r for r in fresh['rows'] if r['key']==key)
            if current['selection_state']=='selected':
                raise AlreadySelected()
            if current['selection_state']!='none':
                if diagnostics is not None:
                    from pathlib import Path
                    import json
                    cv2.imwrite(str(Path(diagnostics)/'prepress_selection_failure.png'),fresh_image)
                    (Path(diagnostics)/'prepress_selection_failure.json').write_text(
                        json.dumps(current,ensure_ascii=False,default=lambda v:np.asarray(v).tolist(),indent=2),encoding='utf-8')
                raise RuntimeError('按下前网页选择已变化，保留当前选择。')
        def click_choice(retry=False):
            # Pale borders can merge with a shadow or nearby text. The OCR
            # label itself is inside the actual hit target; its middle stays
            # safely clear of that unreliable bottom border.
            press=(x+w*.3,y+max(1,h*(.35 if retry else .12)),max(2,w*.4),max(2,h*.25))
            click_options={'before_press':still_empty}
            if fast:click_options['quick']=True
            try:mouse.click_box(press, image.shape, **click_options)
            except AlreadySelected:pass
            mouse.move((x+w*.5,min(image.shape[0]-5,y+h+10)),image.shape,quick=True)
        # Clear only this button's label, then continue toward the next row.
        click_choice()
        mouse.wait(.12 if fast else .4)
        _, verified = scan()
        current = next(r for r in verified['rows'] if r['key'] == key)
        if fast and current['selection_state']=='none':
            # Remote video can lag behind the accepted click. Observe first;
            # an immediate second click can toggle the accepted choice off.
            second_row=current
            for delay in (.12,.2,.35):
                mouse.wait(delay)
                _,second=scan()
                second_row=next(r for r in second['rows'] if r['key']==key)
                if (second_row['selection_state']!='none'
                        or getattr(mouse,'interference_count',0)!=revision):break
            if second_row['selection_state']=='none' and getattr(mouse,'interference_count',0)==revision:
                if diagnostics is not None:
                    from pathlib import Path
                    import json
                    with (Path(diagnostics)/'click_recovery.jsonl').open('a',encoding='utf-8') as log:
                        log.write(json.dumps({'key':key,'attempt':2,'basis':'two_fresh_empty_checks_no_manual_input'})+'\n')
                click_choice(retry=True)
                mouse.wait(.12)
                _,second=scan()
                second_row=next(r for r in second['rows'] if r['key']==key)
                # A retry also needs remote-frame acknowledgement. Previously
                # only 120 ms was allowed here, even on a visibly lagging KVM.
                for delay in (.2,.35,.6,.8):
                    if (second_row['selection_state']=='selected'
                            or getattr(mouse,'interference_count',0)!=revision):break
                    mouse.wait(delay)
                    _,second=scan()
                    second_row=next(r for r in second['rows'] if r['key']==key)
            current=second_row
        if (current['selection_state']=='selected' and judgment_name(current['selected'])!=wanted
                and on_manual_conflict is not None):
            if submit:
                submit=False
                on_manual_conflict()
            continue
        if current['selection_state'] != 'selected' or judgment_name(current['selected']) != wanted:
            if diagnostics is not None:
                from pathlib import Path
                import json
                cv2.imwrite(str(Path(diagnostics)/'choice_verification_failure.png'),snapshot())
                (Path(diagnostics)/'choice_verification_failure.json').write_text(json.dumps({
                    'key':key,'wanted':wanted,'observed':current,
                    'last_click':getattr(mouse,'last_click',None)},ensure_ascii=False,
                    default=lambda v:np.asarray(v).tolist(),indent=2),encoding='utf-8')
            raise RuntimeError('选项点击未核验成功，停止提交。')
    if before_ready is not None:
        image,screen=scan()
        overall=next((r for r in screen['rows'] if r['key']=='overall'),None)
        rationale_ready=(overall['selection_state']=='selected' and judgment_name(overall['selected'])==answers.get('overall')
                         if overall is not None else all(r['selection_state']=='selected' and judgment_name(r['selected'])==answers.get(r['key']) for r in screen['rows']))
        if rationale_ready:
            updated=before_ready(image,screen)
            if updated is not None:bound=updated
    if not submit:
        missing=[key for key in keys if key not in answers]
        return ('已有推荐已回填；仍有 '+str(len(missing))+' 项需要你补选。' if missing else '评分已核对，已保留网页现有选择。') + '请你检查后手动点击 Submit ratings；助手正在等待，不会自动提交。'
    def ready():
        image, screen = scan()
        missing=[r['key'] for r in screen['rows'] if r['selection_state'] != 'selected' or
                judgment_name(r['selected']) != answers[r['key']]]
        if not screen['submit_enabled'] or missing:
            if diagnostics is not None:
                from pathlib import Path
                import json
                cv2.imwrite(str(Path(diagnostics)/'submit_validation_failure.png'),image)
                (Path(diagnostics)/'submit_validation_failure.json').write_text(json.dumps({
                    'submit_enabled':screen['submit_enabled'],'missing_or_conflicting':missing,
                    'rows':screen['rows'],'submit_boxes':screen['submit_boxes']},ensure_ascii=False,default=lambda x:np.asarray(x).tolist(),indent=2),encoding='utf-8')
            raise RuntimeError('评分未全部核验或提交按钮不可用。')
        return image,screen
    image, screen = ready()
    def commit():
        ready()
        before_submit()  # Durable attempt record; never automatically retry Submit.
    x,y,w,h=screen['submit_boxes'][0]
    border=control_box(image,(x,y,w,h))
    press=(x+1,y+h-1,max(1,w-2),1)
    if border is not None:
        bx,by,bw,bh=border
        if y+h+1<by+bh-2:press=(bx+4,by+bh-4,bw-8,1)
    mouse.click_box(press, image.shape, before_press=commit)
    return '已点击 Submit ratings；请核对网页是否换题。本题不会自动重复提交。'
