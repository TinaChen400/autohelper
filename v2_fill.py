"""Single-overall v2 filling: protect existing text, no final OCR readback."""
from pathlib import Path
import json
from rating_reader import refresh_selections,judgment_name
from v2_handbook import record

def fill(detector,snapshot,mouse,bound,answers,before_submit,*,submit,before_ready,diagnostics):
    image,screen=bound
    if set(answers)!={'overall'}:raise RuntimeError('v2 回填缺少有效总体选择')
    fresh=snapshot();rows=refresh_selections(fresh,screen['rows'])
    if len(rows)!=1 or rows[0]['key']!='overall':raise RuntimeError('v2 表单不属于单项整体偏好')
    row=rows[0];wanted=answers['overall']
    if row['selection_state']=='selected' and judgment_name(row['selected'])!=wanted:
        raise RuntimeError('v2 保留已有不同人工选项，不覆盖或提交。')
    if row['selection_state']=='none':
        name=next(n for n in row['options'] if judgment_name(n)==wanted)
        def unchanged():
            current=refresh_selections(snapshot(),screen['rows'])[0]
            if current['selection_state']!='none':raise RuntimeError('v2 点击前人工选择变化，保留现场。')
        mouse.click_box(row['options'][name],fresh.shape,before_press=unchanged)
        mouse.wait(.4)
    elif row['selection_state']!='selected':raise RuntimeError('v2 选项状态不明，不猜测覆盖。')
    # This acknowledgement precedes typing; there is no post-input answer scan.
    image=snapshot();row=refresh_selections(image,screen['rows'])[0]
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
