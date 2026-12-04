"""Fill the inline Elo rationale after the overall choice is verified."""
import json
from pathlib import Path

from conversation_rationale import locate,field_text,readback_matches,keyboard_safe_comment
from same_rating_dialog import empty_field_press


def is_placeholder(contents):
    normalized=''.join(c for c in contents.lower() if c.isalnum())
    return normalized.startswith(('requiredin12sentences','requiredln12sentences','requiredinl2sentences','reguiredin12sentences'))


def prepare_field(flow,image,screen):
    """Locate/read the field before choosing, while models may still run."""
    lines=flow.detector.ui_lines(image,max_aspect=120)
    field=locate(lines,image,flow.detector)
    if field is None:raise RuntimeError('未确认总体理由输入框。')
    x,y,w,h=field
    saved={'field':field,'shape':image.shape,'folder':str(Path(flow.audio_folder).resolve()),
           'pixels':image[y:y+h,x:x+w].copy(),
           'contents':field_text(flow.detector,image,field)}
    flow.legacy_rationale_field=saved
    return saved


def cached_field(flow,image,ignore=None):
    saved=getattr(flow,'legacy_rationale_field',None)
    if not saved or saved['shape']!=image.shape or saved['folder']!=str(Path(flow.audio_folder).resolve()):return None
    x,y,w,h=saved['field'];current=image[y:y+h,x:x+w].copy();original=saved['pixels'].copy()
    if ignore is not None:
        # Ignore only our pointer in previously verified blank focus padding.
        px,py,pw,ph=ignore
        a,b=max(0,px-x-12),max(0,py-y-20)
        c,d=min(w,px+pw-x+12),min(h,py+ph-y+24)
        current[b:d,a:c]=original[b:d,a:c]
    return saved if current.shape==original.shape and current.tobytes()==original.tobytes() else None


def complete(controller,image,screen,judgments):
    flow=controller.flow
    rows=screen['rows']
    if len(rows)!=1 or rows[0].get('selection_state')!='selected':
        raise RuntimeError('整体偏好尚未确认选中，未填写理由。')
    from rating_reader import judgment_name,refresh_selections,submit_enabled,refresh_submit_boxes
    winner=judgment_name(rows[0]['selected'])
    fast=getattr(flow,'direct_result_fill',False) is True
    prepared=cached_field(flow,image) if fast else None
    if fast and prepared is None:prepared=prepare_field(flow,image,screen)
    if prepared:
        field=prepared['field']
    else:
        lines=flow.detector.ui_lines(image,max_aspect=120)
        field=locate(lines,image,flow.detector)
        if field is None:raise RuntimeError('未确认总体理由输入框。')
    folder=Path(flow.audio_folder);path=folder/'legacy_overall_rationale.json'
    saved=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    contents=prepared['contents'] if prepared else field_text(flow.detector,image,field)
    placeholder=is_placeholder(contents)
    if contents and not placeholder:
        if saved and saved.get('winner')==winner and readback_matches(saved['text'],contents):
            boxes=refresh_submit_boxes(flow.detector,image,screen['submit_boxes'])
            return image,{**screen,'submit_boxes':boxes,'submit_enabled':submit_enabled(image,boxes)}
        raise RuntimeError('理由框已有文字，保留原文；尚未确认是助手输入的内容。')
    from localized_justification import load_localized_evidence
    from preference_variety import remember,recent_texts
    try:localized=load_localized_evidence(flow,allow_inference=False)
    except (ValueError,OSError):
        from audio_lab.quick_delivery import load_timing_evidence
        try:localized=load_timing_evidence(flow)
        except (ValueError,OSError):localized={'state':'unavailable','observations':[]}
    try:
        report=json.loads((folder/'model_comparison.json').read_text(encoding='utf-8'))
        localized={**localized,'paired_transcripts':report.get('transcripts',{})}
    except (OSError,ValueError):pass
    context=json.loads((folder/'task_context.json').read_text(encoding='utf-8'))
    evidence=dict((controller.record.data.get('model') or {}).get('judgments',judgments))
    evidence={key:value for key,value in evidence.items() if key not in ('quality','speaker')}
    evidence['overall']=judgments['overall']
    current_observations=judgments['overall'].get('evidence',{}).get('delivery_observations',[])
    if current_observations:
        localized={**localized,'delivery_observations':[*localized.get('delivery_observations',[]),*current_observations]}
    from audio_lab.original_rationale import load as load_prepared_rationale
    prepared_reason=load_prepared_rationale(folder,winner)
    if prepared_reason is not None:
        text=keyboard_safe_comment(prepared_reason['text'])
    elif getattr(flow,'detailed_rationale_required',False) is True:
        raise RuntimeError('本题缺少已绑定的具体听感理由；保留评分，不再用 more natural 固定模板回填。')
    else:
        # Compatibility for saved historical replays/older forms only.
        from rationale_style import evidence_reason
        text=keyboard_safe_comment(evidence_reason(winner,evidence,localized,context,recent=recent_texts(flow)))
    fresh=flow.snapshot();controller.guard_question()
    if fast:
        if cached_field(flow,fresh) is None:raise RuntimeError('理由框内容或布局已变化，未覆盖。')
    else:
        field=locate(flow.detector.ui_lines(fresh,max_aspect=120),fresh,flow.detector)
        if field is None:raise RuntimeError('输入前未重新确认理由框。')
    press=empty_field_press(fresh,field)
    if press is None:raise RuntimeError('未确认理由框内空白位置。')
    def before_press():
        controller.guard_question()
        # The current blank field was checked immediately above. Moving our
        # pointer over it must not trigger another pixel/OCR validation.
        if fast:return
        current=flow.snapshot()
        if not fast:
            reading=field_text(flow.detector,current,field)
            if reading and not is_placeholder(reading):
                raise RuntimeError('理由输入前文字已变化，未覆盖。')
        checked=refresh_selections(current,rows)[0]
        if checked['selected']!=rows[0]['selected'] or checked['selection_state']!='selected':
            raise RuntimeError('输入前整体选择变化。')
    path.write_text(json.dumps({'winner':winner,'text':text,'state':'typing'},ensure_ascii=False),encoding='utf-8')
    flow.mouse.click_box(press,fresh.shape,before_press=before_press,quick=True)
    previous_speed=getattr(flow.mouse,'fast_reason_typing',False)
    # Direct dispatch means start now, not instant keyboard input.
    flow.mouse.fast_reason_typing=False
    try:flow.mouse.type_ascii(text)
    finally:
        flow.mouse.fast_reason_typing=previous_speed
    for _ in range(3):
        flow.mouse.wait_observation(.4);fresh=flow.snapshot()
        if readback_matches(text,field_text(flow.detector,fresh,field,expected=text)):
            path.write_text(json.dumps({'winner':winner,'text':text,'state':'verified'},ensure_ascii=False),encoding='utf-8')
            remember(flow,winner,text)
            boxes=refresh_submit_boxes(flow.detector,fresh,screen['submit_boxes'])
            return fresh,{**screen,'rows':refresh_selections(fresh,rows),'submit_boxes':boxes,
                'submit_enabled':submit_enabled(fresh,boxes)}
    raise RuntimeError('理由已输入但读回未匹配，保留文字，不重复输入。')
