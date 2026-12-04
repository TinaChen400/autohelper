"""Reference expression matching: independent of preference and speaker identity."""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

OPTIONS = ('A much closer', 'A closer', 'About the same', 'B closer', 'B much closer')
VARIANT = 'reference_delivery_match'
NATURALNESS = 'naturalness_five_level'
SCENE = 'scene_fit_five_level'
NATURAL_OPTIONS = ('A much better','A better','About the same','B better','B much better')


def options_for(variant):
    if variant==VARIANT:return OPTIONS
    if variant in (NATURALNESS,SCENE):return NATURAL_OPTIONS
    raise ValueError('Unknown five-level task variant')


def task_profile(lines):
    if profile(lines):return VARIANT
    text=compact(' '.join(t for _,t,s in lines if s>=.75))
    if 'readthesceneandtheline' in text and 'samevoice' in text:return SCENE
    if ('bothclipssaythesamelineinthesamevoice' in text
            and 'more naturallikearealpersontalking'.replace(' ','') in text):
        return NATURALNESS
    labels={compact(t) for _,t,s in lines if s>=.8}
    if ({compact(v) for v in NATURAL_OPTIONS}<=labels
            and not labels.intersection({'overallpreference','personalikeness','speakersimilarity','pronunciationfaithfulness'})):
        if 'fittothescene' in labels:return SCENE
        if 'naturalness' in labels:return NATURALNESS
    return None


def five_level_options_seen(lines):
    labels={compact(t) for _,t,s in lines if s>=.8}
    return any({compact(v) for v in values}<=labels for values in (OPTIONS,NATURAL_OPTIONS))


def compact(text):
    return re.sub('[^a-z0-9]', '', text.lower())


def profile(lines):
    text = compact(' '.join(t for _, t, s in lines if s >= .75))
    return ('reference' in text and 'timingpausesemphasisemotion' in text
            and ('notwhosevoice' in text or 'judgehowthewordsaresaid' in text))


def rationale_heading(text):
    return compact(text).startswith('whyisyourchoiceclosertothereference')


def naturalness_heading(text):
    return compact(text).startswith('whyoneortwosentences')


def short_player_view(detector,image):
    """Locate known five-level AB forms using short labels, never long prose."""
    from vision import player_buttons,associate
    from rating_reader import question_marker
    lines=detector.ui_lines(image,max_aspect=18)
    variant=task_profile(lines)
    if variant not in (NATURALNESS,SCENE):return None
    buttons=player_buttons(image,threshold=170)
    inputs=[np.asarray(q)[:,1].max() for q,t,s in lines if s>=.8 and compact(t)=='inputs']
    if len(inputs)!=1:return None
    # Browser/tab icons can resemble triangles. Only controls BELOW this
    # actual Inputs heading are audio candidates; a real reference remains.
    buttons=[item for item in buttons if item[0][1]>inputs[0]]
    if len(buttons)!=2:return None
    targets,issues=associate(lines,buttons,image.shape)
    targets,issues=detector.include_locked(image,lines,targets,issues)
    if set(targets)!={'A','B'} or targets['A'].state=='locked':return None
    if not {'prompt','run'}<=dict(question_marker(lines)).keys():return None
    confirmed=detector.compact_marker_consensus(image,lines)
    if confirmed is None:confirmed=detector.marker_consensus(image,lines)
    if confirmed is None:confirmed=detector.partial_marker_consensus(image,lines)
    if confirmed is None:return None
    lines=list(confirmed)
    return targets,lines


def read_context(detector,image,targets,variant,folder):
    """One bounded text-panel read; scene is context, not audio evidence."""
    from audio_lab.durable_io import write_json
    import cv2
    lines=detector.ui_lines(image,max_aspect=18)
    boundary=min(t.label[1] for name,t in targets.items() if name in ('A','B'))
    headings=[np.asarray(q) for q,t,s in lines if s>=.8 and compact(t)=='inputs'
              and np.asarray(q)[:,1].max()<boundary]
    top=int(max(q[:,1].max() for q in headings)) if headings else 0
    crop=image[top:max(top+1,int(boundary)),:]
    observed=detector.ui_lines(crop,max_aspect=180)
    text=' '.join(t for q,t,s in sorted(observed,key=lambda r:(np.asarray(r[0])[:,1].mean(),np.asarray(r[0])[:,0].min()))
                  if s>=.8 and 'translate to english' not in t.lower())
    text=re.sub(r'\s+',' ',text).strip()
    scene=''
    if variant==SCENE:
        match=re.search(r'\bScene\s*:\s*(.+?)\s*\bLine\s*:\s*(.+)',text,re.I)
        if not match:raise RuntimeError('场景题的 Scene 与 Line 未完整读出，未开始模型评分。')
        scene,target=match.groups()
    else:
        match=re.search(r'\bLine\s*:\s*(.+)',text,re.I)
        target=match[1] if match else ''
        if not target:raise RuntimeError('自然度题的 Line 未完整读出。')
    target=target.strip().strip('"\u201c\u201d')
    context={'target_text':target,'scene':scene,'supported_english_text':True,
             'context_variant':variant,'source':'current_input_panel_ocr','ocr_text':text}
    cv2.imwrite(str(Path(folder)/'five_level_context.png'),crop)
    write_json(Path(folder)/'task_context.json',context)
    return context


def faint_field(image,lines,heading=rationale_heading):
    """Recover four measured border sides even when text joins a contour."""
    import cv2
    heads=[np.asarray(q) for q,t,s in lines if s>=.8 and heading(t)]
    if len(heads)!=1:return None
    left,bottom=heads[0][:,0].min(),heads[0][:,1].max()
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    horizontal=cv2.morphologyEx((gray<253).astype(np.uint8)*255,
                              cv2.MORPH_OPEN,np.ones((1,120),np.uint8))
    bars=[cv2.boundingRect(c) for c in cv2.findContours(horizontal,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]]
    fields=set()
    for bx,by,bw,bh in bars:
        if not (abs(bx-left)<20 and .2*gray.shape[1]<bw<.95*gray.shape[1]):continue
        for tx,ty,tw,th in bars:
            if not (bottom<ty<bottom+65 and 35<by-ty<160 and tw>.6*bw
                    and abs(tx+tw-bx-bw)<12):continue
            y1,y2=ty+4,by-3
            xs=[x for x in range(max(0,bx-12),min(gray.shape[1],bx+8))
                if np.mean(gray[y1:y2,x]<253)>.8]
            rs=[x for x in range(max(0,bx+bw-8),min(gray.shape[1],bx+bw+12))
                if np.mean(gray[y1:y2,x]<253)>.8]
            if xs and rs:
                fields.add((min(xs),ty,max(rs)-min(xs)+1,by+bh-ty))
    return next(iter(fields)) if len(fields)==1 else None


def read_form(detector, image, variant=VARIANT, *, require_submit=True):
    import cv2
    from rating_reader import selected_state, submit_enabled, question_marker
    from conversation_rationale import locate
    allowed=options_for(variant)
    heading=naturalness_heading if variant in (NATURALNESS,SCENE) else rationale_heading
    label={NATURALNESS:'naturalness',SCENE:'fittothescene',VARIANT:'closertothereference'}[variant]
    # OCR at native/expanded scale; require all five literal labels, never
    # infer coordinates by dividing a row or substituting old A/B buttons.
    for scale in (1.5, 2.5):
        lines = detector.ui_lines(cv2.resize(image, None, fx=scale, fy=scale,
                                           interpolation=cv2.INTER_CUBIC), max_aspect=120)
        lines = [(np.asarray(q)/scale, t, s) for q, t, s in lines or []]
        labels = [(q,t) for q,t,s in lines if s >= .8 and compact(t) == label]
        if len(labels) != 1:
            continue
        q,_ = labels[0]
        x,y = q.min(axis=0); right,bottom = q.max(axis=0)
        options = {}
        for quad,t,s in lines:
            name = next((v for v in allowed if compact(v) == compact(t)), None)
            if name and s >= .8 and abs(quad[:,1].mean() - q[:,1].mean()) < 40:
                if name in options:
                    raise RuntimeError('参考表达五档选项重复，未点击。')
                left,top = quad.min(axis=0); r,b = quad.max(axis=0)
                options[name] = tuple(map(int,(left,top,r-left,b-top)))
        submits = []
        for quad,t,s in lines:
            if s >= .8 and compact(t) == 'submitvote':
                left,top = quad.min(axis=0); r,b = quad.max(axis=0)
                submits.append(tuple(map(int,(left,top,r-left,b-top))))
        if set(options) != set(allowed) or (len(submits) != 1 if require_submit else len(submits)>1):
            continue
        try:
            field = locate(lines,image,detector,heading_predicate=heading,max_width=.95)
        except RuntimeError as exc:
            if '输入框' not in str(exc):raise
            field=faint_field(image,lines,heading)
        if field is None:
            continue
        selected,state,evidence = selected_state(image,options)
        row = dict(key=variant,label_box=tuple(map(int,(x,y,right-x,bottom-y))),
                   options=options,selected=selected,selection_state=state,selection_evidence=evidence)
        return dict(rows=[row],submit_boxes=submits,submit_enabled=submit_enabled(image,submits),
                    field=field,question_marker=question_marker(lines),
                    form_schema=dict(required_keys=[variant],rationale_required=True,basis=variant,
                                     option_values={variant:list(allowed)}))
    return None


def source_hashes():
    root = Path(__file__).resolve().parent
    return {n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in
            ('reference_delivery.py','audio_lab/reference_delivery_review.py','integrated_app.py',
             'conversation_rationale.py','remote_ratings.py','audio_lab/gemma_audio_probe.py',
             'human_mouse.py','workflow.py','rating_reader.py','vision.py','five_level_worker.py',
             'audio_lab/models/gemma4-e4b-audio/source.json')}


def binding(folder):
    folder = Path(folder)
    session = json.loads((folder/'session.json').read_text(encoding='utf-8'))
    marker = dict(session['question_marker'])
    if not all(str(marker.get(k,'')).isdigit() and len(str(marker[k])) >= 5 for k in ('prompt','run')):
        raise ValueError('参考表达题缺少完整题号。')
    variant=session.get('question_variant')
    expected=['A','B'] if variant in (NATURALNESS,SCENE) else ['Input','A','B']
    options_for(variant)
    if session.get('player_order') != expected:
        raise ValueError('不是已绑定的参考表达题。')
    bound=dict(variant=variant,question_marker=marker,audio_sha256={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest()
                for n in expected},source_sha256=source_hashes())
    if variant==SCENE:
        context=json.loads((folder/'task_context.json').read_text(encoding='utf-8'))
        if not context.get('scene') or not context.get('target_text'):raise ValueError('场景或台词未读全。')
        bound['scene']=context['scene'];bound['line']=context['target_text']
    return bound


def load_result(folder):
    result = json.loads((Path(folder)/'reference_delivery_result.json').read_text(encoding='utf-8'))
    if result.get('state') != 'ready' or result.get('binding') != binding(folder):
        raise ValueError('五档题结果未就绪或题号、录音、代码已变化。')
    if result.get('choice') not in options_for(result['binding']['variant']) or len(result.get('rationale','')) < 50:
        raise ValueError('参考表达结果不完整。')
    return result


def analyze(flow):
    """Own worker lifecycle, retain recordings and errors on failed inference."""
    from audio_lab.durable_io import write_json
    folder = Path(flow.audio_folder)
    variant=flow.five_level_task
    flow.analysis_started_at = time.monotonic()
    flow.log('analysis_started',variant=variant)
    try:
        flow.stop_audio()
        from preference_variety import recent_texts
        write_json(folder/'five_level_recent.json',list(recent_texts(flow)))
        from five_level_worker import get_worker
        worker=get_worker()
        flow.pipeline_process=worker.process
        try:worker.compare(folder,flow.event)
        finally:flow.pipeline_process=None
        result = load_result(folder)
        elapsed=time.monotonic()-flow.analysis_started_at
        flow.comparison_record.update(reference_delivery=result,model={'state':'draft_ready',
            'elapsed_seconds':elapsed,
            'judgments':{variant:{'judgment':result['choice'],'reason':result['rationale']}}},
            timings={'first_round_to_model_seconds':time.monotonic()-flow.chain_finished_at,
                'first_round_seconds':max(0,flow.chain_finished_at-flow.comparison_record.started),
                'model_ready_since_session_seconds':time.monotonic()-flow.comparison_record.started})
        write_json(folder/'pipeline_status.json',{'state':'draft_ready','variant':variant,'elapsed_seconds':elapsed,
            'stage_timings':{'joint_audio_comparison':result['elapsed_seconds'],
                             'worker_wait_and_ipc':max(0,elapsed-result['elapsed_seconds'])}})
        flow.log('reference_delivery_ready',choice=result['choice'])
        flow.log('analysis_completed',state='draft_ready',variant=variant)
    except Exception as exc:
        reason=str(exc)
        write_json(folder/'pipeline_status.json',{'state':'needs_review','reason':reason,'variant':variant})
        write_json(folder/'reference_delivery_failure.json',{'state':'failed','reason':reason,'variant':variant})
        flow.comparison_record.update(model={'state':'needs_review','reason':reason,'judgments':{},
            'elapsed_seconds':time.monotonic()-flow.analysis_started_at})
        flow.log('reference_delivery_failed',reason=reason)
    finally:
        flow.analysis_done.set()


def fill(flow):
    from remote_ratings import RatingController
    from conversation_rationale import field_text, readback_matches, keyboard_safe_comment
    from same_rating_dialog import empty_field_press
    from rating_reader import submit_enabled, refresh_submit_boxes
    from audio_lab.durable_io import write_json
    variant=getattr(flow,'five_level_task',VARIANT)
    while not flow.analysis_done.is_set():
        flow.status('自然度五档分析中：比较本题 A/B 的具体听感。' if variant==NATURALNESS else
                    '参考表达分析中：比较参考与 A/B 的停顿、重音和情绪。')
        flow.mouse.wait(.25)
    model=(flow.comparison_record.data.get('model') or {})
    if model.get('state')=='needs_review':
        raise RuntimeError('本题分析失败：'+str(model.get('reason','请查看分析日志')))
    result = load_result(flow.audio_folder)
    flow.quiet_players()  # Failure retains result; never pretend audio paused.
    flow.ensure_rating_identity()
    controller = RatingController(flow)
    image = flow.snapshot()
    screen = None
    for _ in range(flow.settings.max_scrolls):
        screen = read_form(flow.detector,image,variant)
        if screen:
            break
        flow.mouse.scroll(image.shape,down=True,notches=3,quick=True)
        flow.mouse.wait(.3)
        image = flow.snapshot()
    if screen is None:
        raise RuntimeError('五档表单未完整识别，结果已保存。')
    flow.comparison_record.update(form_schema=screen['form_schema'])
    row = screen['rows'][0]
    contents = field_text(flow.detector,image,screen['field'])
    if contents and compact(contents) != 'whydidyoupreferthisparticularresponseoverall':
        raise RuntimeError('理由框已有文字，保留原文。')
    if row['selection_state'] != 'none':
        raise RuntimeError('五档选项已有选择或状态不明，保留现场。')
    # Retain the localized blank field before dispatch; no second full OCR.
    field = screen['field']
    x,y,w,h=field
    before_field=image[y:y+h,x:x+w].copy()
    judgments = {variant:{'judgment':result['choice']}}
    image = controller.apply_row(image,row,judgments,defer_verification=True)
    if controller.attempt_counts.get(variant,0)!=1:
        raise RuntimeError('参考表达选项未发送，未填写理由。')
    text = keyboard_safe_comment(result['rationale'])
    # A changed textarea (including user typing) is not an empty field just
    # because the row dispatch succeeded. Check only this established crop.
    from vision import scene_difference
    x,y,w,h=field
    if scene_difference(before_field,image[y:y+h,x:x+w])>2:
        raise RuntimeError('参考表达理由框已变化，保留文字，未输入。')
    press = empty_field_press(image,field)
    if press is None:
        raise RuntimeError('参考表达理由框空白位置未确认。')
    path = Path(flow.audio_folder)/'reference_delivery_fill.json'
    write_json(path,{'state':'typing','text':text,'choice':result['choice']})
    flow.mouse.click_box(press,image.shape,before_press=controller.guard_question,quick=True)
    previous = getattr(flow.mouse,'fast_reason_typing',False)
    flow.mouse.fast_reason_typing = False
    try:
        flow.mouse.type_ascii(text)
    finally:
        flow.mouse.fast_reason_typing = previous
    fresh = flow.snapshot()
    if not readback_matches(text,field_text(flow.detector,fresh,field,expected=text)):
        raise RuntimeError('参考表达理由读回未匹配，保留文字，不重复输入。')
    boxes = refresh_submit_boxes(flow.detector,fresh,screen['submit_boxes'])
    screen = {**screen,'submit_boxes':boxes,'submit_enabled':submit_enabled(fresh,boxes)}
    write_json(path,{'state':'verified','text':text,'choice':result['choice']})
    from preference_variety import remember
    remember(flow,result['choice'],text)
    flow.log('reference_delivery_filled',choice=result['choice'],rationale=text)
    if flow.auto_submit:
        controller.press_submit(fresh,screen,verify_answers=False)
    else:
        flow.status('五档选择与理由已填入，停在提交前。')
