"""Single-overall v2 filling: protect existing text, no final OCR readback."""
from pathlib import Path
import json,time
from rating_reader import judgment_name
from v2_selection import refresh as refresh_selections
from v2_handbook import record

def fresh_form(detector,image,previous=None):
    from v2_form_binding import read
    return read(detector,image,previous)

def bound_row(image,reference):
    """Reuse read labels only on the same actual row; tolerate one hover/selection."""
    if not reference:return None
    import numpy as np
    from copy import deepcopy
    from rating_reader import button_region
    old,row=reference
    if old.shape!=image.shape or len(row.get('options',{}))!=4 or row.get('key')!='overall':return None
    def stable(box):
        x,y,w,h=map(int,box)
        if min(x,y)<0 or min(w,h)<=0 or x+w>image.shape[1] or y+h>image.shape[0]:return None
        return np.max(np.abs(old[y:y+h,x:x+w].astype(float)-image[y:y+h,x:x+w].astype(float)),axis=2)<35
    label=stable(row['label_box'])
    if label is None or np.mean(label)<.92:return None
    lx,ly,lw,lh=map(int,row['label_box'])
    if np.mean(np.max(image[ly:ly+lh,lx:lx+lw],axis=2)<160)<.08:return None
    unchanged=0;changed=[]
    for name,textbox in row['options'].items():
        box=row.get('selection_evidence',{}).get(name,{}).get('button_box') or button_region(old,textbox)
        if not box:return None
        pixels=stable(box)
        if pixels is None:return None
        rim=np.concatenate((pixels[:3].ravel(),pixels[-3:].ravel(),pixels[:,:3].ravel(),pixels[:,-3:].ravel()))
        # Remote compression and the adjacent hover tooltip can alter a few
        # edge pixels on TWO controls. Require 95% actual pixels and rims,
        # plus the independent heading and three peer controls, not 97%.
        if np.mean(pixels)>=.95 and np.mean(rim)>=.95:unchanged+=1
        else:changed.append((name,textbox,box,pixels,rim))
    if unchanged<3 or len(changed)>1:return None
    current=refresh_selections(image,[deepcopy(row)])[0]
    for name,textbox,box,pixels,rim in changed:
        if np.mean(pixels)>=.80 and np.mean(rim)>=.90:continue
        fresh=button_region(image,textbox)
        if (not fresh or max(abs(a-b) for a,b in zip(box,fresh))>8
                or current['selection_evidence'][name]['state']!='selected'):return None
    if current['selection_state'] not in ('none','selected'):return None
    return current

def current_row(detector,image,reference=None):
    cached=bound_row(image,reference)
    if cached is not None:
        detector.v2_hover_binding_reused={'actual_row_pixels':True,'unchanged_peer_controls':3,'label_verified':True}
        return cached
    from rating_reader import dimensions_from_lines
    rows=dimensions_from_lines(detector.rating_lines(image),image.shape)
    if len(rows)==1 and rows[0]['key']=='overall' and len(rows[0]['options'])==3 and reference:
        import numpy as np
        from rating_reader import button_region
        old_image,old_row=reference
        missing=set(old_row['options'])-set(rows[0]['options'])
        anchors=all(label in old_row['options'] and max(abs(a-b) for a,b in zip(box,old_row['options'][label]))<=8
                    for label,box in rows[0]['options'].items())
        if len(old_row['options'])==4 and anchors and len(missing)==1 and next(iter(missing)) in ('Both Good','Both Bad'):
            label=next(iter(missing));box=old_row['options'][label]
            old_border=button_region(old_image,box);border=button_region(image,box)
            if old_border and (border is None or max(abs(a-b) for a,b in zip(old_border,border))<=8):
                x,y,w,h=old_border
                a=old_image[y:y+h,x:x+w].astype(float);b=image[y:y+h,x:x+w].astype(float)
                # Retain the already-read label only on the unchanged real
                # control. Local cursor/hover damage is bounded; no blank or
                # displaced page can recover a label from coordinates alone.
                if a.shape==b.shape and a.size:
                    stable=np.max(np.abs(a-b),axis=2)<35
                    rim=np.concatenate((stable[:3].ravel(),stable[:,:3].ravel(),stable[:,-3:].ravel()))
                    if np.mean(stable)>=.80 and np.mean(rim)>=.90:
                        rows[0]['options'][label]=box
                        detector.v2_hover_binding_reused={'label':label,'anchors':3,'same_control_pixels':True}
    if len(rows)!=1 or rows[0]['key']!='overall' or len(rows[0]['options'])!=4:
        # Browser focus/selection can move the card. The old row must not be
        # reused; read the actual complete card locally, including its fields.
        # Carry the already verified single-overall schema into fresh discovery.
        # The reader still locates every current control and rationale/footer;
        # this passes no old geometry and cannot make an incomplete card valid.
        previous=None
        if reference and reference[1].get('key')=='overall' and len(reference[1].get('options',{}))==4:
            previous={'overall_only':True}
        rows=fresh_form(detector,image,previous)['rows']
    if len(rows)!=1 or rows[0]['key']!='overall' or len(rows[0]['options'])!=4:raise RuntimeError('v2 当前实际四选项未读全，未猜测为空或重复点击。')
    return refresh_selections(image,rows)[0]

class FormMoved(RuntimeError):pass

def acknowledge_choice(detector,snapshot,mouse,reference,wanted,previous=None,*,seconds=5):
    """Wait for the requested choice, never acknowledge the previous selection."""
    deadline=time.monotonic()+seconds
    while True:
        image=snapshot();row=current_row(detector,image,reference)
        state=row['selection_state'];selected=judgment_name(row['selected']) if row.get('selected') else None
        if state=='selected' and selected==wanted:return image,row,True
        if state=='selected' and selected!=previous:
            raise RuntimeError('v2 等待选中时出现其他选择，保留现场。')
        if time.monotonic()>=deadline:return image,row,False
        mouse.wait_observation(.2)

def fill(detector,snapshot,mouse,bound,answers,before_submit,*,submit,before_ready,diagnostics):
    image,screen=bound
    if set(answers)!={'overall'}:raise RuntimeError('v2 回填缺少有效总体选择')
    fresh=snapshot();screen=fresh_form(detector,fresh,screen);rows=refresh_selections(fresh,screen['rows'])
    if len(rows)!=1 or rows[0]['key']!='overall':raise RuntimeError('v2 表单不属于单项整体偏好')
    row=rows[0];wanted=answers['overall']
    reference=(fresh,row)
    from v2_retest_ownership import prior_choice
    owned_previous=prior_choice(mouse,diagnostics,row,submit)
    if row['selection_state']=='selected' and judgment_name(row['selected'])!=wanted:
        if not owned_previous:raise RuntimeError('v2 保留已有不同人工选项，不覆盖或提交。')
        record('owned_retest_choice_replacement_authorized',folder=diagnostics,previous=owned_previous,new=wanted,submit_allowed=False)
    replace_owned=bool(owned_previous and judgment_name(row.get('selected'))!=wanted)
    if row['selection_state']=='none' or replace_owned:
        for attempt in range(5):
            name=next(n for n in row['options'] if judgment_name(n)==wanted)
            target=row['options'][name]
            def unchanged():
                current=current_row(detector,snapshot(),reference)
                if replace_owned:
                    if prior_choice(mouse,diagnostics,current,submit)!=owned_previous:
                        raise RuntimeError('v2 复测旧选项已变化，保留现场。')
                elif current['selection_state']!='none':raise RuntimeError('v2 点击前人工选择变化，保留现场。')
                actual=next(box for label,box in current['options'].items() if judgment_name(label)==wanted)
                if max(abs(a-b) for a,b in zip(target,actual))>8:raise FormMoved('v2 按下前实际选项位置变化，取消旧坐标点击。')
            try:
                mouse.click_box(target,fresh.shape,before_press=unchanged)
                break
            except FormMoved as exc:
                record('choice_relocated_before_press',folder=diagnostics,attempt=attempt+1,error=str(exc),input_sent=False)
                if attempt==4:raise
                fresh=snapshot();screen=fresh_form(detector,fresh,screen);row=current_row(detector,fresh)
                reference=(fresh,row)
                if row['selection_state']!='none':raise RuntimeError('v2 重新定位时已有选择，保留现场。')
        image,row,confirmed=acknowledge_choice(detector,snapshot,mouse,reference,wanted,owned_previous)
        if not confirmed:
            # A second press is allowed only on a freshly verified actual row
            # which still has exactly the original permitted state.
            record('choice_acknowledgement_timeout',folder=diagnostics,wanted=wanted,
                   observed=row.get('selected'),seconds=5,input_sent=True)
            if row['selection_state']!='none' and not (replace_owned and prior_choice(mouse,diagnostics,row,submit)==owned_previous):
                raise RuntimeError('v2 点击后状态不明确，保留现场，不补点。')
            fresh=image;reference=(fresh,row)
            name=next(n for n in row['options'] if judgment_name(n)==wanted)
            target=row['options'][name]
            mouse.click_box(target,fresh.shape,before_press=unchanged)
            record('choice_retried_after_verified_state',folder=diagnostics,wanted=wanted,max_additional_clicks=1)
            image,row,confirmed=acknowledge_choice(detector,snapshot,mouse,reference,wanted,owned_previous)
            if not confirmed:raise RuntimeError('v2 重新核验后补点一次仍未确认目标选项，保留现场。')
        record('choice_target_acknowledged',folder=diagnostics,wanted=wanted,observed=row['selected'])
    elif row['selection_state']!='selected':raise RuntimeError('v2 选项状态不明，不猜测覆盖。')
    # This acknowledgement precedes typing; there is no post-input answer scan.
    image=snapshot();row=current_row(detector,image,reference)
    if row['selection_state']!='selected' or judgment_name(row['selected'])!=wanted:
        raise RuntimeError('v2 选项点击未响应，记录现场后停止，不重复盲点。')
    screen={**screen,'rows':[row]}
    updated=before_ready(image,screen)
    if updated:image,screen=updated
    if not submit:return 'v2 已回填，当前运行未授权提交。'
    typing_epoch=getattr(mouse,'interference_count',0)
    boxes=screen.get('submit_boxes',[])
    if len(boxes)!=1:raise RuntimeError('v2 未定位唯一 Submit，不猜坐标。')
    # Fixed/footer buttons retain their bound geometry. If typing changes it,
    # only re-locate Submit locally, never re-OCR the answer or restart audio.
    from conversation_form import control_box
    fresh=snapshot();box=control_box(fresh,boxes[0])
    if box is None:
        import re,numpy as np
        start=max(0,boxes[0][1]-80)
        candidates=[]
        for q,text,confidence in detector.ui_lines(fresh[start:],max_aspect=30):
            if confidence>=.6 and re.sub('[^a-z]','',text.lower()) in ('submit','submitratings'):
                points=np.asarray(q);x,y=points.min(axis=0);r,b=points.max(axis=0)
                candidates.append((int(x),int(y)+start,int(r-x),int(b-y)))
        if len(candidates)!=1:raise RuntimeError('v2 输入后 Submit 局部定位不唯一，保留答案不猜坐标。')
        box=control_box(fresh,candidates[0]) or candidates[0]
    def commit():
        if getattr(mouse,'interference_count',0)!=typing_epoch:
            raise RuntimeError('v2 填写后发生人工操作，保留答案，未自动提交。')
        before_submit()
    mouse.click_box(box,fresh.shape,before_press=commit)
    record('submit_clicked',folder=diagnostics,final_ocr_readback=False,choice=wanted)
    return 'v2 已单次点击 Submit；等待实际换题确认，不重复提交。'
