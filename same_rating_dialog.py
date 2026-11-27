"""Screenshot-only same-rating justification, with evidence and input readback."""
import random
import re
import time
from pathlib import Path

import cv2
import numpy as np


def normalized(text):
    return re.sub(r'[^a-z0-9]', '', text.lower())


def character_counter(text):
    # Remote OCR inserts a literal dot between the denominator and label.
    # Keep both numbers and the complete label mandatory.
    return re.fullmatch(r'\s*(\d+)\s*/\s*(\d+)\s*[.]?\s*characters\s*', text, re.I)


def same_question(first,second):
    """Compare request scope/constraints, not the literal OCR wording."""
    if normalized(first)==normalized(second):return True
    from justification_content import request_kind
    if not first or not second:return False
    if re.findall(r'\b(?:not|never|only|except)\b',first.lower())!=re.findall(r'\b(?:not|never|only|except)\b',second.lower()):return False
    def constraints(text):
        return [(int(n),unit.rstrip('s')) for n,unit in re.findall(r'\b(\d+)\s*(characters?|words?|sentences?)\b',text.lower())]
    a,b=constraints(first),constraints(second)
    if a and b and a!=b:return False
    try:
        return request_kind(first)==request_kind(second)
    except ValueError:return False


def choose_question(native,enlarged):
    """A zoomed second line must not replace a complete visible question."""
    from justification_content import request_kind
    valid=[]
    for text in (native,enlarged):
        try:request_kind(text)
        except ValueError:continue
        valid.append(text)
    if len(valid)==2 and not same_question(*valid):
        from remote_ratings import ReviewPending
        raise ReviewPending('两次读取的理由要求不一致，等待重新核对。')
    return max(valid,key=len) if valid else enlarged or native


def dialog_lines(detector, image, offset=(0,0), scale=1):
    enlarged=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC) if scale!=1 else image
    lines,_=detector.ocr(enlarged,use_cls=False)
    result=[]
    for quad,text,score in lines or []:
        if score<.85:continue
        points=np.asarray(quad,dtype=float)/scale+offset
        left,top=np.floor(points.min(axis=0)).astype(int)
        right,bottom=np.ceil(points.max(axis=0)).astype(int)
        result.append(((int(left),int(top),int(right-left+1),int(bottom-top+1)),text,score))
    return result


def empty_field_press(image,field):
    """Choose verified blank padding, away from the placeholder being reread.

    The mouse moves BEFORE before_press OCR. A random point in the whole
    textarea can cover its question with an I-beam or remote arrow.
    """
    x,y,w,h=field
    margin=max(5,round(h*.1));pw=max(12,round(w*.25));ph=max(4,round(h*.1))
    bottom_margin=max(margin,25)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    for top in range(y+h-bottom_margin-ph,y+max(margin,13)-1,-ph):
        for left in (x+round(w*.12),x+round(w*.4),x+w-margin-pw):
            patch=gray[top:top+ph,left:left+pw]
            # Inspect a cursor-sized halo too, so a pointer tail cannot hide
            # the adjacent line even when the click point itself is blank.
            halo=gray[top-11:min(y+h-3,top+ph+24),
                      max(x+2,left-5):min(x+w-2,left+pw+16)]
            if (patch.shape==(ph,pw) and halo.size and
                    np.mean(halo>235)>.995):return (left,top,pw,ph)
    return None


def read_dialog(detector, image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    contours,_=cv2.findContours((gray>225).astype('uint8')*255,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if image.shape[1]*.2<w<image.shape[1]*.8 and image.shape[0]*.2<h<image.shape[0]*.85:
            if cv2.contourArea(contour)>.9*w*h:candidates.append((x,y,w,h))
    found=[]
    for x,y,w,h in candidates:
        crop=image[y:y+h,x:x+w]
        lines=dialog_lines(detector,crop)
        titles=[box for box,text,_ in lines if normalized(text)=='allratingsarethesame']
        confirms=[box for box,text,_ in lines if normalized(text)=='confirmsubmit']
        counts=[(box,text) for box,text,_ in lines if character_counter(text)]
        if not titles:continue
        # Remote scaling, hover repaint and the pointer can make small footer
        # labels disappear in whole-modal OCR. Retry the actual footer pixels
        # at higher resolution, then map coordinates back to the fresh frame.
        # Go Back is unrelated to confirmation and need not be readable.
        if not confirms or not counts:
            top=round(h*.65)
            footer=dialog_lines(detector,crop[top:],offset=(0,top),scale=2)
            if not confirms:confirms=[box for box,text,_ in footer if normalized(text)=='confirmsubmit']
            if not counts:counts=[(box,text) for box,text,_ in footer if character_counter(text)]
        if (len(titles)!=1 or len(confirms)!=1 or len(counts)!=1
                or confirms[0][0]<w*.5 or confirms[0][1]<h*.75
                or counts[0][0][1]>=confirms[0][1]):
            from remote_ratings import ReviewPending
            raise ReviewPending('已看到同选理由弹窗，但控件未完整读清，保持页面等待核对。')
        fields=[]
        for low,high in ((25,80),(8,24),(3,12)):
            edges=cv2.Canny(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),low,high)
            shapes,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for contour in shapes:
                a,b,c,d=cv2.boundingRect(contour)
                if (w*.75<c<w*.98 and h*.12<d<h*.4 and b>titles[0][1]+titles[0][3]
                        and b+d<counts[0][0][1]+4):
                    def same_field(old):
                        ox,oy,ow,oh=old
                        overlap=max(0,min(a+c,ox+ow)-max(a,ox))*max(0,min(b+d,oy+oh)-max(b,oy))
                        return overlap/max(1,c*d+ow*oh-overlap)>.75
                    if not any(same_field(old) for old in fields):fields.append((a,b,c,d))
            # Only retry an absent outline. Multiple distinct fields remain
            # ambiguous; a softer threshold must not choose one arbitrarily.
            if fields:break
        if len(fields)!=1:
            from remote_ratings import ReviewPending
            raise ReviewPending('理由弹窗输入框未唯一确认，未点击或输入。')
        field=fields[0]
        a,b,c,d=field
        contents=' '.join(text for (lx,ly,lw,lh),text,_ in sorted(lines,key=lambda v:(v[0][1],v[0][0]))
                          if a<=lx and b<=ly and lx+lw<=a+c+3 and ly+lh<=b+d+3)
        count=int(re.search(r'(\d+)\s*/',counts[0][1]).group(1))
        minimum=int(re.search(r'/\s*(\d+)',counts[0][1]).group(1))
        # The empty field contains the actual question (placeholder), not an
        # answer. Once typing hides it, use its durable copy for this question.
        field_crop=crop[b:b+d,a:a+c]
        enlarged=dialog_lines(detector,field_crop,scale=2)
        enlarged_text=' '.join(text for _,text,_ in sorted(enlarged,key=lambda v:(v[0][1],v[0][0])))
        question=choose_question(contents,enlarged_text) if count==0 else ''
        if count and enlarged_text:
            contents=min((value for value in (contents,enlarged_text) if value),key=lambda value:abs(len(value)-count))
        instruction=' '.join(text for (lx,ly,lw,lh),text,_ in lines
                             if ly>titles[0][1]+titles[0][3] and ly+lh<b)
        bx,by,bw,bh=confirms[0]
        from rating_reader import button_region
        body=button_region(crop,confirms[0])
        # Enabled button fill must be dark across its surface, not just text.
        button=crop[max(0,by-6):min(h,by+bh+6),max(0,bx-5):min(w,bx+bw+5)]
        enabled=bool(button.size and np.mean(cv2.cvtColor(button,cv2.COLOR_BGR2GRAY)<110)>.6)
        # Clicking the label itself puts the pointer over the words during
        # before_press OCR. Use visible dark padding BELOW the label instead.
        # Keep the label box for independent layout and text verification.
        confirm_press=None
        if enabled:
            py=by+bh+3
            padding=crop[py:py+3,bx:bx+bw]
            if (py+3<h and padding.shape[:2]==(3,bw)
                    and np.mean(cv2.cvtColor(padding,cv2.COLOR_BGR2GRAY)<110)>.95):
                confirm_press=(x+bx,y+py,bw,3)
        found.append({'box':(x,y,w,h),'field':(x+a,y+b,c,d),
                      'field_press':empty_field_press(image,(x+a,y+b,c,d)) if count==0 else None,
                      'confirm':(x+bx,y+by,bw,bh),'confirm_press':confirm_press,'count':count,
                      'confirm_body':tuple((x+body[0],y+body[1],body[2],body[3])) if body else None,
                      'text':contents if count else '', 'question':question,
                      'instruction':instruction,'minimum':minimum,'enabled':enabled})
    return found[0] if len(found)==1 else None


def make_reason(judgments, choices, recent=(), rng=None, *, question='', context=None,localized=None,minimum=20,evidence_required=False):
    """Content comes from the current question and evidence, never randomness."""
    from justification_content import brief_reason, supported_reason
    if evidence_required:
        return supported_reason(judgments,choices,question,context,localized,minimum=minimum)
    return brief_reason(judgments,choices,question,context,localized,recent=recent,minimum=minimum)


def dialog_differences(first,second,require_empty=False):
    if not first or not second:return ['dialog']
    differences=[]
    if first.get('minimum',20)!=second.get('minimum',20):differences.append('minimum')
    if require_empty and second['count']!=0:differences.append('count')
    if (first['count']==second['count']==0 and
            not same_question(first.get('question',''),second.get('question',''))):differences.append('question')
    for key in ('box','field','confirm'):
        # OCR letter boxes jitter when tiny labels are repainted. Compare the
        # independently measured button surface when both observations have it.
        anchor='confirm_body' if key=='confirm' and (first.get('confirm_body') or second.get('confirm_body')) else key
        a,b=first.get(anchor),second.get(anchor)
        if not a or not b or max(abs(v-u) for v,u in zip(a,b))>(8 if key=='field' else 3):differences.append(key)
    return differences


def same_dialog(first, second):
    return not dialog_differences(first,second)


def input_status(flow,stage,**details):
    row={'stage':stage,**details}
    flow.comparison_record.update(same_rating_input_status=row)
    progress=getattr(flow,'question_progress',None)
    if progress is not None:
        label=('理由输入前复核未通过' if details.get('differences') else
               '等待理由确认结果' if stage=='confirm_sent' else '填写提交理由')
        progress.save('submit_pending',label=label,subphase='justification',justification_stage=stage)


def check_dialog(flow,stage,before,after,require_empty=False):
    differences=dialog_differences(before,after,require_empty)
    if differences:
        input_status(flow,stage,differences=differences,before=before,after=after)
        flow.log('justification_input_blocked',stage=stage,differences=differences,before=before,after=after)
        from remote_ratings import ReviewPending
        raise ReviewPending('理由输入前复核未通过（'+stage+': '+', '.join(differences)+'），未填写。')


def handle_dialog(flow, image):
    """Called before any post-submit scrolling. Returns whether a modal exists."""
    dialog=read_dialog(flow.detector,image)
    if not dialog:return False
    if not getattr(flow,'auto_submit',False):return True
    from remote_ratings import ReviewPending
    record=flow.comparison_record
    pending=record.data.get('same_rating_justification',{})
    if pending.get('state')=='confirm_sent':
        raise ReviewPending('确认提交已发送但弹窗仍在，保留记录等待人工核对，不重复点击。')
    rows=getattr(flow,'submitted_screen',{}).get('rows',[])
    choices={row['key']:row.get('selected') for row in rows if row['key']!='factor'}
    from rating_reader import judgment_name
    choices={key:judgment_name(value or '') for key,value in choices.items()}
    if record.data.get('direct_submission_choices'):
        choices=dict(record.data['direct_submission_choices'])
        choices.pop('factor',None)
    if not choices and record.data.get('submission_observation',{}).get('result')=='pending':
        # After an explicit saved-round resume, screen coordinates are gone,
        # but the two verified choices and pending click remain durable. The
        # modal itself proves submission is awaiting justification, not done.
        required=record.data.get('form_schema',{}).get('required_keys',[])
        saved=record.data.get('remote_ratings',{})
        if required and set(required)<={'quality','speaker','pronunciation','naturalness','overall'}:
            choices={key:saved.get(key,{}).get('judgment') for key in required}
    judgments=(record.data.get('model') or {}).get('judgments',{})
    if pending and pending.get('choices')!=choices:
        if pending.get('state')=='planned' and dialog['count']==0:
            pending={**pending,'choices':choices}
        else:raise ReviewPending('理由记录与提交选项不一致，等待核对。')
    question=(dialog.get('question','') if dialog['count']==0 else
              pending.get('question') or dialog.get('instruction',''))
    question=question.strip() or dialog.get('instruction','').strip() or 'Explain the reason for the selected ratings.'
    from justification_content import BRIEF_OBSERVATIONS, MAX_REASON_CHARS, request_kind
    context=getattr(flow,'transcript_context',{}) or {}
    if not context and getattr(flow,'audio_folder',None):
        from fault_guard import read
        context=read(Path(flow.audio_folder)/'task_context.json')
    try:
        kind=request_kind(question)
        can_replan=bool(pending and pending.get('state')=='planned' and dialog['count']==0)
        if pending.get('question') and not same_question(question,pending['question']) and not can_replan:
            raise ValueError('理由框的问题与已保存要求不同，保留文字等待核对。')
        if pending.get('question') and not can_replan:question=pending['question']
        if pending and not can_replan and pending.get('basis') not in ('localized_phrase_flow','measured_comparison','general_preference'):
            raise ValueError('理由记录缺少可核对的生成来源，保留已有文字，未自动确认。')
        from localized_justification import load_localized_evidence
        try:localized=load_localized_evidence(flow,allow_inference=False)
        except (ValueError,OSError):localized={'state':'unavailable','observations':[],'audio_sha256':{}}
        if localized.get('state')!='supported':
            from audio_lab.quick_delivery import load_timing_evidence
            try:
                localized=load_timing_evidence(flow)
                record.update(overall_timing_review=localized)
            except (ValueError,OSError,EOFError):pass
        if pending and not can_replan:
            # Preserve the durable text after typing starts.
            text=pending['text']
        else:
            from preference_variety import recent_texts
            text=make_reason(judgments,choices,recent_texts(flow),
                             question=question,context=context,localized=localized,minimum=dialog.get('minimum',20))
        local_phrases={phrase.format(winner=choices.get('overall')) for phrase in BRIEF_OBSERVATIONS['local_flow']}
        uses_local=bool(localized.get('state')=='supported' and
                        (text in local_phrases or text.startswith(('In "',"In '")) or 'smoother phrasing' in text))
        if can_replan:
            pending={**pending,'question':question,'request_kind':kind,'text':text,
                     'minimum':dialog.get('minimum',20),'basis':'localized_phrase_flow' if uses_local else 'general_preference',
                     'phrase_level_evidence':uses_local,
                     'localized_observation':localized['observations'][0] if uses_local else None,
                     'audio_sha256':localized.get('audio_sha256',{}) if uses_local else {}}
            record.update(same_rating_justification=pending)
    except (ValueError,RuntimeError,OSError) as exc:raise ReviewPending(str(exc)) from exc
    if (not text.isascii() or not dialog.get('minimum',20)<=len(text)<=MAX_REASON_CHARS
            or any(not 32<=ord(c)<=126 for c in text)):
        raise ReviewPending('英文理由长度或字符不符合当前输入要求，未填写。')
    flow.mouse.wait_observation(.2)
    fresh=flow.grab(flow.hwnd)[0]
    verified=read_dialog(flow.detector,fresh)
    check_dialog(flow,'initial_recheck',dialog,verified)
    if not pending:
        if verified['count']!=0:raise ReviewPending('理由框已有内容，保留人工填写，不覆盖。')
        has_local=uses_local
        pending={'state':'planned','text':text,'choices':choices,'basis':'localized_phrase_flow' if has_local else 'general_preference',
                 'word_level_evidence':False,'phrase_level_evidence':has_local,
                 'localized_observation':localized['observations'][0] if has_local else None,
                 'audio_sha256':localized['audio_sha256'],'question':question,'request_kind':kind,
                 'minimum':dialog.get('minimum',20),'target_text':context.get('target_text',''),
                 'task_instructions':context.get('instructions','')}
        record.update(same_rating_justification=pending)
        flow.status(f'已读取本题理由要求：{question}；正在按当前两项选择与音频依据填写。')
        flow.log('justification_question_read',question=question,request_kind=kind,
                 target_text=context.get('target_text',''),word_level_evidence=False,phrase_level_evidence=has_local)
    if verified['count']==0 and pending['state']=='planned':
        press=verified.get('field_press',verified['field'])
        if press is None:raise ReviewPending('理由框内未确认可避开提示文字的空白点击区，未填写。')
        input_status(flow,'field_ready')
        def before_field():
            try:latest=read_dialog(flow.detector,flow.grab(flow.hwnd)[0])
            except ReviewPending as exc:
                input_status(flow,'before_field',differences=['read_dialog'],reason=str(exc))
                flow.log('justification_input_blocked',stage='before_field',differences=['read_dialog'],reason=str(exc))
                raise
            check_dialog(flow,'before_field',verified,latest,require_empty=True)
        flow.mouse.click_box(press,fresh.shape,before_press=before_field)
        # Persist before dispatch: crash/partial delivery never authorizes retyping.
        pending={**pending,'state':'typing'};record.update(same_rating_justification=pending)
        input_status(flow,'typing')
        flow.status('正在逐字填写本题英文短理由；单词和标点处会稍作停顿。')
        flow.mouse.type_ascii(text)
    elif normalized(verified['text'])!=normalized(text):
        raise ReviewPending('理由框内容与保存理由不一致，保留文字等待核对。')
    def verify_text():
        current=flow.grab(flow.hwnd)[0]
        observed=read_dialog(flow.detector,current)
        if (not same_dialog(verified,observed) or normalized(observed['text'])!=normalized(text)
                or observed['count']!=len(text) or not observed['enabled']):
            raise ReviewPending('理由输入尚未完整读回或确认按钮未启用，未点击确认。')
        return current,observed
    # The remote cursor can cover the short first line after typing. Move to
    # the blank lower-left modal margin without clicking or altering focus.
    mx,my,mw,mh=verified['box']
    flow.mouse.move((mx+mw*.12,my+mh*.91),fresh.shape,quick=True)
    flow.mouse.wait_observation(.5)
    current,observed=verify_text()
    pending={**pending,'state':'filled_verified'};record.update(same_rating_justification=pending)
    delay=random.SystemRandom().uniform(3,5)
    flow.status(f'英文理由已填写并核对：{text}；{delay:.1f} 秒后确认提交。')
    flow.log('justification_review_wait',seconds=delay,text=text)
    flow.mouse.wait_observation(delay)
    current,observed=verify_text()
    def before_confirm():
        verify_text()
        record.update(same_rating_justification={**pending,'state':'confirm_sent','sent_epoch':time.time()})
        input_status(flow,'confirm_sent')
    press=observed.get('confirm_press',observed['confirm'])
    if press is None:raise ReviewPending('确认按钮的可点击边界未读清，保留理由等待核对。')
    flow.mouse.click_box(press,current.shape,before_press=before_confirm)
    flow.recent_justifications=(*getattr(flow,'recent_justifications',()),text)[-8:]
    from preference_variety import remember
    remember(flow,choices.get('overall'),text)
    flow.log('justification_confirm_clicked',text=text)
    return True
