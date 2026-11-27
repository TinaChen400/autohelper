"""Extension-free Arena controls for an explicitly bound remote window."""
import html
import json
from difflib import SequenceMatcher
import os
import re
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from arena_review import (PLAYBOOKS, auto_route, explainer_suggestion, flight_suggestion, input_inventory,
                          merge_visible_text, next_review_stage, pick_playbook, preview_candidates, recommendation,
                          walk_explainer_pages)


def new_arena_detector():
    from isolated_ocr import IsolatedOCR
    from vision import Detector
    detector=Detector(ocr=IsolatedOCR(timeout=45,recognition_batch=4,recognition_threads=4))
    detector.ui_cache_size=48
    detector.arena_small_text=True
    return detector


def arena_region_lines(detector, image, bounds, row_span, max_aspect):
    """Read overlapping strips, assigning each detected line to one strip."""
    import numpy as np
    left,top,right,bottom=bounds
    width=image.shape[1]
    overlap=14
    x0,x1=max(0,left-overlap),min(width,right+overlap)
    for start in range(top,bottom,row_span):
        end=min(bottom,start+row_span)
        y0,y1=max(top,start-overlap),min(bottom,end+overlap)
        for quad,value,score in detector.ui_lines(image[y0:y1,x0:x1],max_aspect=max_aspect):
            mapped=np.asarray(quad)+[x0,y0]
            x,y=mapped.mean(axis=0)
            if left<=x<right and start<=y<end:
                yield mapped,value,score


def arena_body_lines(detector, image, top):
    """Bound each OCR request on dense three-pane task pages."""
    height,width=image.shape[:2]
    edges=(0,round(width*.35),round(width*.84),width)
    for column,(left,right) in enumerate(zip(edges,edges[1:])):
        yield from arena_region_lines(detector,image,(left,top,right,height),max(90,round(width*.078)),
                                      55 if column==1 else 100)


def inspect(detector, image):
    import cv2
    import numpy as np

    # Remote Chrome often renders 8–10 pixel labels. Enlarge just the heading
    # band before OCR, retaining original screen coordinates for input.
    band_end = round(image.shape[0]*.27)
    band = cv2.resize(image[:band_end], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    top = [(np.asarray(quad)/2, value, confidence)
           for quad, value, confidence in detector.ui_lines(band, max_aspect=100)]
    body = list(arena_body_lines(detector,image,band_end))
    lines = []
    for quad, value, confidence in top+body:
        x, y = quad.min(axis=0)
        right, bottom = quad.max(axis=0)
        lines.append((value.strip(), (float(x), float(y), float(right-x), float(bottom-y)), confidence))
    width = image.shape[1]
    small_text=getattr(detector,'arena_small_text',False)
    def unique(pattern, area=lambda box: True):
        boxes = [box for value, box, score in lines
                 if score >= .72 and re.fullmatch(pattern, value, re.I) and area(box)]
        if len(boxes) != 1:
            raise RuntimeError('无法唯一定位 ' + pattern)
        return boxes[0]
    left = unique(r'User\s*request', lambda box: box[0] < width*.38)
    try:
        right = unique(r'Evaluation\s*criteria', lambda box: box[0] > width*.65)
    except RuntimeError:
        x0,y0=round(width*.78),max(0,round(left[1]-18))
        heading=image[y0:round(left[1]+28),x0:]
        enlarged=cv2.resize(heading,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        for quad,value,confidence in detector.ui_lines(enlarged,max_aspect=42):
            a,b=(np.asarray(quad)/3).min(axis=0)
            c,d=(np.asarray(quad)/3).max(axis=0)
            lines.append((value.strip(),(a+x0,b+y0,c-a,d-b),confidence))
        right = unique(r'Evaluation\s*criteria', lambda box: box[0] > width*.78
                       and abs(box[1]-left[1])<max(14,image.shape[0]*.021))
    def tabs_in(items):
        matches = {}
        for value, box, score in items:
            # KVM compression can turn the small "o" into "a" or the "n" into "r".
            match = re.fullmatch(r'Resp[oa][nr]se\s*([AB8])(?:\b.*)?', value, re.I)
            if (score >= .72 and match and max(width*.12, left[0]+left[2]+20) < box[0] < width*.72
                    and abs(box[1]-left[1]) < max(14, image.shape[0]*.021)):
                side = 'A' if match[1].upper() == 'A' else 'B'
                if side in matches:
                    return {}
                matches[side] = box
        return matches
    tabs = tabs_in(lines)
    if set(tabs) != {'A','B'}:
        x, y = round(width*.12), max(0, round(left[1]-18))
        strip = image[y:round(left[1]+24), x:round(width*.72)]
        for scale in (3,4):
            enlarged = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            tab_lines = []
            for quad, value, confidence in detector.ui_lines(enlarged, max_aspect=100):
                points = np.asarray(quad)/scale
                a, b = points.min(axis=0)
                c, d = points.max(axis=0)
                tab_lines.append((value.strip(), (a+x, b+y, c-a, d-b), confidence))
            for side, box in tabs_in(tab_lines).items():
                tabs.setdefault(side,box)
            if set(tabs) == {'A','B'}:
                break
        if set(tabs) != {'A','B'}:
            labels = ' / '.join(value for value, _, _ in tab_lines if value)
            raise RuntimeError('未能同时识别 A/B 作品页签。'+(f' 读到：{labels}' if labels else ''))
    preview = (tabs['A'][0]-6, max(left[1], tabs['A'][1])+38, right[0]-10, image.shape[0]*.91)
    if preview[2]-preview[0] < width*.25:
        raise RuntimeError('预览区太窄，请展开评审窗口。')
    body = sorted((box[1], box[0], value) for value, box, _ in lines
                  if left[1]+left[3]+4 < box[1] and box[0]+box[2] < preview[0])
    prompt = []
    for _, _, value in body:
        if re.match(r'Input\s*files\b', value, re.I):
            break
        prompt.append(value)
    marker = tuple(match.groups() for value, box, score in lines if score >= .72 and box[0]>width*.72
                   for match in [re.search(r'\bSample\s*(\d+)\s*o[ft]\s*(\d+)', value, re.I)] if match)
    identity = (marker, re.sub(r'[^a-z0-9]', '', ''.join(prompt[:8]).lower()))
    if not prompt:
        raise RuntimeError('无法读取左侧需求，请恢复题目布局。')
    inside = lambda b: preview[0] < b[0] and b[0]+b[2] < preview[2] and preview[1] < b[1] < preview[3]
    overall = next((box for value, box, score in lines if score >= .72
                    and box[0] > right[0]-10 and re.fullmatch(r'Overall\s*quality', value, re.I)), None)
    overall_y = overall[1] if overall else float('inf')
    criteria = []
    for value, box, _ in sorted(lines, key=lambda line: (line[1][1], line[1][0])):
        if box[0] < right[0]-10 or not right[1]+right[3] < box[1] < overall_y:
            continue
        if re.match(r'^\d{1,2}[.)]\s*\D', value):
            criteria.append(value)
        elif criteria and not re.fullmatch(r'Good|Bad|Response\s*[AB]|.*rated', value, re.I):
            if not re.match(r'^(?:Good|Bad|Response\s*[AB])\b', value, re.I):
                criteria[-1] += ' ' + value
    if small_text:
        from arena_text import rubric_text
        x=max(0,round(right[0]-width*.014))
        y=round(right[1]+right[3]+2)
        end=min(round(image.shape[0]*.86),round(overall_y) if overall else image.shape[0])
        crop=image[y:end,x:width-8]
        if crop.size:
            gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
            occupied=np.flatnonzero((gray<155).sum(axis=1)>=7)
            if occupied.size:
                enhanced=rubric_text(crop[:occupied[-1]+5])
                if enhanced and len(enhanced)>=len(criteria):
                    criteria=enhanced
    left_panel = (max(0, round(left[0]-12)), round(left[1]+left[3]+5),
                  round(preview[0]-7), round(image.shape[0]*.93))
    asset_header=next(((box,match[1]) for value,box,_ in lines if box[0]<preview[0]
                       for match in [re.fullmatch(r'Input\s*files(?:\s*(\d+))?',value,re.I)] if match),None)
    asset_heading=asset_header[0] if asset_header else None
    assets={}
    if asset_heading:
        for value,box,score in lines:
            if score<.70 or not (box[0]+box[2]<preview[0] and box[1]>asset_heading[1]+asset_heading[3]):
                continue
            match=re.fullmatch(r'(?:[a-z0-9_.-]+/)*([a-z0-9][a-z0-9_. -]*\.(?:mp4|webm|pdf|md|txt|png|jpe?g|webp))',value,re.I)
            if match:
                name=match[1].lower().replace(' ','_')
                if name in assets:
                    assets[name]=None
                else:
                    assets[name]=box
        if small_text and asset_header[1] and len(assets)!=int(asset_header[1]):
            from arena_text import asset_rows
            located=asset_rows(image,(max(0,round(asset_heading[0]-3)),round(asset_heading[1]+asset_heading[3]+3),
                                      round(preview[0]-7),round(image.shape[0]*.95)),int(asset_header[1]))
            if located:
                assets=located
    def find_preview(pattern):
        try:
            return unique(pattern,inside)
        except RuntimeError:
            if small_text and re.search(r'Explainer|Animation',pattern,re.I):
                from arena_text import play_labels
                candidates=[box for label,box in play_labels(image,preview) if re.fullmatch(pattern,label,re.I)]
                if len(candidates)==1:
                    return candidates[0]
            raise
    def find_toolbar(pattern):
        tx,ty,_,th=tabs['A']
        left,top=max(0,round(tx-18)),round(ty+th+2)
        right,bottom=min(width,round(tx+width*.12)),round(ty+th+38)
        enlarged=cv2.resize(image[top:bottom,left:right],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        candidates=[]
        for quad,value,score in detector.ui_lines(enlarged,max_aspect=42):
            if score>=.72 and re.fullmatch(pattern,value.strip(),re.I):
                points=np.asarray(quad)/3
                a,b=points.min(axis=0)
                c,d=points.max(axis=0)
                candidates.append((a+left,b+top,c-a,d-b))
        if len(candidates)!=1:
            raise RuntimeError('未能唯一识别评审工具栏上的 '+pattern)
        return candidates[0]
    return (identity, tabs, preview, '\n'.join(prompt), find_preview,
            left_panel, criteria, find_toolbar, assets,
            [value for value,box,score in lines if score>=.72 and inside(box)], asset_header)


def same_question(expected, observed):
    old_marker, old_prompt = expected
    marker, prompt = observed
    if len(old_marker)==len(marker)==1:
        return old_marker==marker
    if old_prompt == prompt:
        return True
    return min(len(old_prompt), len(prompt)) >= 100 and SequenceMatcher(
        None, old_prompt, prompt, autojunk=False).ratio() >= .90


def review_profile(prompt, criteria, assets):
    profile=pick_playbook(prompt)
    rubric=' '.join(criteria).casefold()
    if (profile=='通用交互' and any(name.endswith('.pdf') for name in assets)
            and 'optimization loop' in rubric and 'technical explainer' in rubric):
        return '论文动画讲解'
    return profile


def selected_response(frame, tabs):
    """Read the active tab's lighter background, away from the text."""
    import numpy as np

    brightness = {}
    for side, (x, y, width, height) in tabs.items():
        left, top = round(x), round(y)
        right = round(x+width)
        bottom = round(y+height)
        patch = frame[bottom+1:bottom+4, left:right]
        if not patch.size:
            return None
        brightness[side] = float(np.median(patch))
    difference = brightness['A']-brightness['B']
    if abs(difference) < 3:
        return None
    return 'A' if difference > 0 else 'B'


def modal_video_state(detector, frame):
    """Locate a native Play triangle next to a uniquely read modal timer."""
    import cv2
    import numpy as np
    from playback import parse_timer
    height,width=frame.shape[:2]
    x,y=round(width*.29),round(height*.40)
    crop=frame[y:round(height*.83),x:round(width*.70)]
    enlarged=cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    timers=[]
    for quad,text,score in detector.ui_lines(enlarged,max_aspect=35):
        timer=parse_timer(text)
        if score>=.75 and timer:
            points=np.asarray(quad)/2+[x,y]
            timers.append((timer,points.min(axis=0),points.max(axis=0)))
    if len(timers)!=1:
        return None,None
    timer,(tx,ty),(_,bottom)=timers[0]
    left,top=max(0,round(tx-30)),max(0,round(ty-5))
    icon=frame[top:round(bottom+5),left:round(tx-3)]
    if not icon.size:
        return timer,None
    gray=cv2.cvtColor(icon,cv2.COLOR_BGR2GRAY)
    contours,_=cv2.findContours((gray>210).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    triangles=[]
    for contour in contours:
        bx,by,bw,bh=cv2.boundingRect(contour)
        vertices=cv2.approxPolyDP(contour,1.3,True)
        if (5<=bw<=16 and 6<=bh<=19 and len(vertices)==3
                and cv2.contourArea(contour)>=11 and np.median(gray)<125):
            points=vertices.reshape(3,2)
            if sum(points[:,0]<bx+bw*.45)==2:
                triangles.append((left+bx,top+by,bw,bh))
    return timer,triangles[0] if len(triangles)==1 else None


def open_criteria(parent, criteria, records, actions, findings=None):
    review = parent
    for widget in review.winfo_children():
        widget.destroy()
    ttk.Label(review, text='根据实际观察选状态。建议只依据你记录的结果。', padding=8).pack(anchor='w')
    if findings:
        from arena_assessment import overall_suggestion
        ttk.Label(review,text=overall_suggestion(criteria,findings),wraplength=580).pack(anchor='w',padx=8)
    if actions:
        history = tk.Text(review, height=min(6, len(actions)), width=85, wrap='word')
        history.insert('1.0', '\n'.join(actions))
        history.configure(state='disabled')
        history.pack(fill='x', padx=8, pady=(0, 6))
    if not criteria:
        ttk.Label(review, text='没有读到编号标准。请展开右侧 Evaluation criteria 后重新读取。').pack(padx=8, pady=8)
    for criterion in criteria:
        row = ttk.Frame(review, padding=(8, 3))
        row.pack(fill='x')
        ttk.Label(row, text=criterion, wraplength=450).pack(side='left', fill='x', expand=True)
        if criterion not in records:
            records[criterion] = (tuple(tk.StringVar(parent, value='未核实') for _ in range(2)),
                                  tk.StringVar(parent))
        entry, evidence = records[criterion]
        for side, result in zip(('A', 'B'), entry):
            ttk.Label(row, text=side).pack(side='left', padx=(6, 2))
            ttk.Combobox(row, textvariable=result, state='readonly', width=7,
                         values=('未核实', '符合', '不符合')).pack(side='left')
        hint = tk.StringVar(review)
        def update(*_, results=entry, output=hint):
            output.set('  /  '.join(recommendation(result.get()) for result in results))
        update()
        traces = [(var, var.trace_add('write', update)) for var in entry]
        def remove_traces(event, pairs=traces, target=row):
            if event.widget is target:
                for var, token in pairs:
                    var.trace_remove('write', token)
        row.bind('<Destroy>', remove_traces)
        ttk.Label(row, textvariable=hint, width=20).pack(side='left', padx=6)
        note = ttk.Frame(review, padding=(8, 0, 8, 6))
        note.pack(fill='x')
        ttk.Label(note, text='观察记录').pack(side='left', padx=(0, 6))
        ttk.Entry(note, textvariable=evidence).pack(side='left', fill='x', expand=True)
        for side in ('A','B'):
            finding=(findings or {}).get(side,{}).get(criterion)
            if findings:
                finding=finding or {'suggestion':'待复核','reason':'这版尚未获得本项证据。'}
                ttk.Label(review,text=f'{side} · {finding["suggestion"]} · {finding["reason"]}',
                          wraplength=580).pack(anchor='w',padx=8)


def translation_page(prompt):
    page = Path(tempfile.mkdtemp(prefix='arena-translation-')) / 'translation.html'
    page.write_text('''<!doctype html><meta charset="utf-8"><title>评审需求翻译</title>
<style>body{font:16px system-ui;margin:2rem;max-width:55rem}pre{white-space:pre-wrap;font:inherit}</style>
<button id="go">翻译为中文</button><pre id="output"></pre><details open><summary>原文</summary><pre id="source">'''
        + html.escape(prompt) + '''</pre></details><script>
const get=id=>document.getElementById(id);
get('go').onclick=async()=>{
 const output=get('output');
 output.textContent='准备浏览器本地翻译…';
 try{
  if(!('Translator' in self))throw Error('请在支持本地翻译的桌面版 Chrome 中打开此文件。');
  const t=await Translator.create({sourceLanguage:'en',targetLanguage:'zh'});
  try{output.textContent=await t.translate(get('source').textContent);}finally{t.destroy();}
 }catch(e){output.textContent=e.message;}
};
</script>''', encoding='utf-8')
    os.startfile(str(page))


def open_arena(app):
    old = getattr(app, 'arena_window', None)
    if old is not None and old.winfo_exists():
        app.arena_reload()
        return
    from PIL import Image, ImageTk
    from assistant import u, W
    from dynamic_app import grab, patches_match, visible_at
    from human_mouse import HumanMouse

    window = ttk.Frame(app.arena_panel)
    window.pack(fill='both', expand=True)
    app.arena_window = window
    status = tk.StringVar(window, value='正在识别评审页…')
    ttk.Label(window, textvariable=status, wraplength=700).pack(fill='x', padx=10, pady=8)
    thumbnail = ttk.Label(window)
    thumbnail.pack()
    prompt_box = tk.Text(window, height=5, width=60, wrap='word')
    prompt_box.pack(fill='both', expand=True, padx=10, pady=4)
    bar = ttk.Frame(window)
    bar.pack(before=thumbnail, padx=8, pady=4)
    bound = None
    displayed = None
    records = {}
    review_rows = []
    findings = {}
    target_text = tk.StringVar(window)
    history = tk.StringVar(window)
    actions = []
    drag_points = []
    current_side = '未标记'
    full_prompt = ''
    profile = tk.StringVar(window, value='通用交互')
    guide = tk.StringVar(window)
    plan_step = ttk.Combobox(window, state='readonly', width=24)
    plan_buttons = ttk.Frame(window)
    running = False
    event = threading.Event()
    compare_pending = False
    reference_folder = None

    def begin(action, point=None, expected=None):
        nonlocal running, bound, event
        if running:
            return
        drag_points.clear()
        try:
            hwnd = app.select_window()
            if action not in ('bind','read') and (bound is None or hwnd != bound[0]):
                raise RuntimeError('目标已变化，请点「开始评审」。')
        except RuntimeError as exc:
            status.set(str(exc))
            return
        if action in ('bind','read'):
            bound = None
        route = auto_route(profile.get(), review_rows, full_prompt) if action in ('autoA', 'autoB') else ()
        if action.startswith('auto') and not route:
            status.set('当前标准没有匹配到可安全执行的流程。可按测试清单选择明确的控件。')
            return
        running = True
        event = threading.Event()
        app.arena_event = event
        previous = bound
        asset_names=input_inventory(full_prompt,displayed[2][8]) if displayed is not None else ()
        needs_reference = action == 'autoA' and bool(asset_names) and reference_folder is None
        saved_reference_folder=reference_folder
        criteria=tuple(review_rows)
        messages={'bind':'正在识别当前题…','read':'正在读取需求与右侧标准…',
                  'autoA':'正在试用 A…','autoB':'正在试用 B…'}
        status.set(messages.get(action,'正在核对预览…'))
        app.status.set(status.get())
        # Request foreground while the clicked Tk window still owns focus.
        # Hiding both Tk windows first can hand focus to an unrelated app.
        try:
            app.activate(hwnd)
        except Exception as exc:
            running = False
            app.arena_event = None
            status.set(str(exc))
            return
        def launch():
            try:
                focused = app.activate(hwnd)
            except Exception as exc:
                finish(hwnd, None, str(exc))
                return
            def work():
                result = None
                evidence = []
                report_folder = None
                samples = []
                try:
                    if not focused or event.wait(.35):
                        raise RuntimeError('未能切到选定的窗口。')
                    detector = getattr(app, 'arena_detector', None) or new_arena_detector()
                    app.arena_detector = detector
                    mouse = HumanMouse(hwnd, event)
                    mouse.context_wait_seconds=12
                    def publish(message):
                        app.root.after(0,lambda: (status.set(message),app.status.set(message)))
                    mouse.on_pause=publish
                    def park(shape):
                        mouse.move((shape[1]*.51, shape[0]*.125), shape, quick=True)
                    initial, _ = grab(hwnd)
                    park(initial.shape)
                    expected_side = None
                    def observe(check_identity=True):
                        mouse.check_context()
                        frame, _ = grab(hwnd)
                        state = inspect(detector, frame)
                        if check_identity and previous is not None and not same_question(previous[1], state[0]):
                            raise RuntimeError('题目或左侧需求已变化，请重新读取。')
                        if expected_side and selected_response(frame, state[1]) != expected_side:
                            raise RuntimeError('无法确认当前仍是选定的 A/B 预览。')
                        mouse.check_context()
                        return frame, state
                    frame, state = observe()
                    def click(find, tab=False, quick=False, asset=False):
                        box = find(state)
                        x, y, width, height = box
                        # Keep the remote pointer below the label. Its rendered
                        # cursor otherwise hides letters during the OCR recheck.
                        hit = (x+width*.2, y+height, width*.6, 2) if tab else box
                        def recheck():
                            latest, current = observe()
                            if latest.shape != frame.shape or any(abs(a-b)>5 for a,b in zip(box,find(current))):
                                raise RuntimeError('按钮位置已变化，已停止。')
                        if asset:
                            # A forwarded cursor can cover the tiny file label.
                            # Verify its text before moving, then require the
                            # surrounding rows to remain still before pressing.
                            recheck()
                            revision=mouse.interference_count
                            guard=(max(0,round(x-8)),max(0,round(y-17)),round(width+16),10)
                            def verify_asset_position():
                                latest,_=grab(hwnd)
                                mouse.check_context()
                                if (mouse.interference_count!=revision or
                                        not patches_match(frame,latest,guard,limit=8)):
                                    raise RuntimeError('素材列表在点击前发生变化，已停止。')
                            mouse.click_box(hit,frame.shape,before_press=verify_asset_position,quick=True)
                            return
                        mouse.click_box(hit, frame.shape, before_press=recheck, quick=quick)
                    if action == 'read':
                        read_budget=240
                        deadline=time.monotonic()+read_budget
                        baseline, original = frame, state
                        lx, ly, right, bottom = state[5]
                        location = ((lx+right)/2, ly+(bottom-ly)*.43)
                        # Verify the sample counter above the rubric. The A/B
                        # tab strip can repaint while the preview is loading.
                        anchor = (round(frame.shape[1]*.90),max(0,round(state[1]['A'][1]-80)),
                                  round(frame.shape[1]*.097),58)
                        def request_frame():
                            mouse.check_context()
                            current, _ = grab(hwnd)
                            if not patches_match(baseline, current, anchor, limit=8):
                                raise RuntimeError('评审页页签变化，已停止读取。')
                            return current
                        def turn_request(down, limit, region, wheel_point):
                            x1, y1, x2, y2 = region
                            current = request_frame()
                            for _ in range(limit):
                                if time.monotonic()>deadline:
                                    raise RuntimeError(f'读取需求或评分栏超过 {read_budget} 秒，停止试用。')
                                mouse.scroll(current.shape, down=down, notches=4, quick=True, point=wheel_point)
                                following = request_frame()
                                if patches_match(current, following, (x1, y1, x2-x1, y2-y1), limit=.4):
                                    return following
                                current = following
                                if down:
                                    yield current
                            raise RuntimeError('已达逐屏读取上限，请核对并手动补读。')
                        for _ in turn_request(False, 30, state[5], location):
                            pass
                        frame, state = observe(False)
                        pages = state[3]
                        mouse.wait(2.0)
                        import cv2
                        for current in turn_request(True, 30, state[5], location):
                            sample = cv2.resize(current[ly:bottom,lx:right], None, fx=1.6, fy=1.6)
                            lines = arena_region_lines(detector,sample,(0,0,sample.shape[1],sample.shape[0]),
                                                       175,100)
                            page = []
                            for _, text, _ in sorted(lines, key=lambda line: (line[0].min(axis=0)[1], line[0].min(axis=0)[0])):
                                if re.match(r'^Input\s*files\b', text.strip(), re.I):
                                    break
                                page.append(text.strip())
                            pages = merge_visible_text(pages, '\n'.join(page))
                            mouse.wait(2.0)
                        for _ in turn_request(False, 30, state[5], location):
                            pass
                        rubric_left = round(state[2][2]+12)
                        rubric_area = (rubric_left, ly, frame.shape[1]-6, round(frame.shape[0]*.80))
                        rubric_point = ((rubric_left+frame.shape[1])/2, ly+(bottom-ly)*.44)
                        for _ in turn_request(False, 24, rubric_area, rubric_point):
                            pass
                        _, rubric = observe(False)
                        evidence.extend(rubric[6])
                        for current in turn_request(True, 24, rubric_area, rubric_point):
                            evidence.extend(inspect(detector, current)[6])
                            mouse.wait(1.35)
                        for _ in turn_request(False, 24, rubric_area, rubric_point):
                            pass
                        park(frame.shape)
                        frame, state = observe(False)
                        inventory=dict(state[8])
                        header=state[10]
                        if header and header[1] and int(header[1])>len(inventory):
                            box=header[0]
                            point=((lx+right)/2,min(frame.shape[0]*.90,box[1]+box[3]+26))
                            for _ in range(5):
                                if time.monotonic()>deadline:
                                    break
                                mouse.scroll(frame.shape,down=True,notches=3,quick=True,point=point)
                                mouse.wait(.4)
                                request_frame()
                                frame,state=observe(False)
                                previous_count=len(inventory)
                                inventory.update(state[8])
                                if len(inventory)==previous_count or len(inventory)>=int(header[1]):
                                    break
                            state=(*state[:8],inventory,*state[9:])
                        if original[0][0] and state[0][0] and original[0][0] != state[0][0]:
                            raise RuntimeError('题号变化，已停止读取。')
                        if not evidence:
                            raise RuntimeError('未读到右侧编号评价标准，已停止试用。')
                        if header and header[1] and sum(box is not None for box in inventory.values())<int(header[1]):
                            raise RuntimeError(f'左侧有 {header[1]} 个素材，部分文件名无法确认，已停止试用。')
                        evidence.insert(0, pages)
                    if route:
                        side = action[-1]
                        input_folder=saved_reference_folder
                        if needs_reference:
                            publish('正在打开左侧 Input files…')
                            import cv2
                            folder = Path(__file__).resolve().parent/'artifacts'/'arena_inputs'/(
                                datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_inputs')
                            folder.mkdir(parents=True)
                            input_folder=folder
                            for filename in asset_names:
                                publish(f'正在核对输入素材 {filename}…')
                                # The attachment list can be below the visible
                                # requirement after returning to its top.
                                for attempt in range(5):
                                    if state[8].get(filename) is not None:
                                        break
                                    x,y,right,bottom=state[5]
                                    header=state[10]
                                    wheel_y=(min(frame.shape[0]*.90,header[0][1]+header[0][3]+26)
                                             if header else y+(bottom-y)*.7)
                                    mouse.scroll(frame.shape,down=attempt>0,notches=4,quick=True,
                                                 point=((x+right)/2,wheel_y))
                                    mouse.wait(.4)
                                    frame,state=observe()
                                if state[8].get(filename) is None:
                                    evidence.append(f'输入素材 {filename} 未能唯一定位，未点击。')
                                    continue
                                def find_asset(data, name=filename):
                                    box=data[8].get(name)
                                    if box is None:
                                        raise RuntimeError(f'左侧 Input files 未唯一识别 {name}，请显示素材列表后重试。')
                                    return box
                                header_guard=(round(frame.shape[1]*.025),round(frame.shape[0]*.135),
                                              round(frame.shape[1]*.19),round(frame.shape[0]*.035))
                                click(find_asset,quick=True,asset=True)
                                park(frame.shape)
                                compact=lambda text:re.sub(r'[^a-z0-9]','',text.lower())
                                name=compact(filename)
                                def has_title(image):
                                    height,width=image.shape[:2]
                                    header=image[round(height*.12):round(height*.58),round(width*.24):round(width*.76)]
                                    enlarged=cv2.resize(header,None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC)
                                    return any(score>=.72 and compact(text.rsplit('/',1)[-1])==name
                                               for _,text,score in detector.ui_lines(enlarged,max_aspect=70))
                                blank_pdf=False
                                for delay in (.8,.9,1.4):
                                    mouse.wait(delay)
                                    modal,_=grab(hwnd)
                                    height,width=modal.shape[:2]
                                    left,right=round(width*.24),round(width*.76)
                                    if has_title(modal):
                                        break
                                    if filename.endswith('.pdf'):
                                        from arena_text import blank_asset_dialog
                                        blank_pdf=blank_asset_dialog(frame,modal)
                                        if blank_pdf and delay==1.4:
                                            break
                                else:
                                    # A no-op click is skippable. An unverified
                                    # overlay must not be clicked or dismissed.
                                    if not patches_match(frame,modal,header_guard,limit=8):
                                        raise RuntimeError(f'素材弹窗身份未确认，停在 {filename}。')
                                    frame,state=observe()
                                    evidence.append(f'输入素材 {filename} 未确认打开，已跳过。')
                                    continue
                                if filename.endswith(('.mp4','.webm')):
                                    timer,play=modal_video_state(detector,modal)
                                    if timer and play and timer[0]==0:
                                        revision=mouse.interference_count
                                        def verify_modal():
                                            fresh,_=grab(hwnd)
                                            mouse.check_context()
                                            guard=(left,round(height*.12),right-left,round(height*.15))
                                            if (mouse.interference_count!=revision or
                                                    not patches_match(modal,fresh,guard,limit=8)):
                                                raise RuntimeError('视频预览已变化，未点击播放。')
                                        mouse.click_box(play,modal.shape,before_press=verify_modal,quick=True)
                                        mouse.wait(min(8,timer[1]))
                                        sample,_=grab(hwnd)
                                        current,_=modal_video_state(detector,sample)
                                        if current and current[1]==timer[1] and current[0]>timer[0]:
                                            modal=sample
                                            evidence.append(f'输入视频 {filename} 已试播，计时推进到 {current[0]}/{current[1]} 秒。')
                                        else:
                                            evidence.append(f'输入视频 {filename} 已尝试播放，未确认计时推进。')
                                    else:
                                        evidence.append(f'输入视频 {filename} 的播放控件未核实，仅保留可见画面。')
                                if filename.endswith(('.mp4','.webm','.png','.jpg','.jpeg','.webp')):
                                    region=modal[round(height*.28):round(height*.76),left:right]
                                    cv2.imwrite(str(folder/(filename+'.png')),region)
                                    evidence.append(f'已打开左侧 {filename}；可见视频画面已留证，完整播放待核对。')
                                elif blank_pdf:
                                    evidence.append(f'输入文件 {filename}：已确认空白预览，跳过正文。')
                                else:
                                    import numpy as np
                                    white=(cv2.cvtColor(modal,cv2.COLOR_BGR2GRAY)>228).astype(np.uint8)
                                    _,_,components,_=cv2.connectedComponentsWithStats(white)
                                    panels=[(px,py,pw,ph) for px,py,pw,ph,area in components[1:]
                                            if .04*height*width<area<.55*height*width
                                            and px<width/2<px+pw and py<height/2<py+ph]
                                    body=''
                                    if len(panels)==1:
                                        px,py,pw,ph=panels[0]
                                        content=modal[py+round(height*.04):py+ph-5,px+10:px+pw-10]
                                        if content.size:
                                            body='；'.join(text.strip() for _,text,score in
                                                detector.ui_lines(content,max_aspect=100) if score>=.78)[:400]
                                    evidence.append(f'输入文件 {filename}：'+
                                        (f'网页预览读到：{body}' if body else '预览无可核实正文，已跳过。'))
                                mouse.check_context()
                                u.keybd_event(27,0,0,0)
                                u.keybd_event(27,0,2,0)
                                for delay in (.6,.6,1):
                                    mouse.wait(delay)
                                    returned,_=grab(hwnd)
                                    if (patches_match(frame,returned,header_guard,limit=8) and
                                            not (blank_pdf and blank_asset_dialog(frame,returned)) and
                                            not has_title(returned)):
                                        break
                                else:
                                    raise RuntimeError(f'{filename} 的预览未确认关闭，已停止。')
                                frame,state=observe()
                                evidence.append(f'输入素材 {filename} 已关闭预览并回到同题。')
                            evidence.append(f'输入素材记录：{folder}')
                            publish(f'素材核对结束，正在试用 {side}…')
                        if selected_response(frame, state[1]) != side:
                            click(lambda data: data[1][side], tab=True, quick=True)
                            park(frame.shape)
                            mouse.wait(1.25)
                            frame, state = observe()
                        if selected_response(frame, state[1]) != side:
                            raise RuntimeError(f'没有确认切到 {side}，未开始试用。')
                        expected_side = side
                        import cv2
                        from arena_assessment import assess_preview,validate_findings
                        report_folder=Path(__file__).resolve().parent/'artifacts'/'arena_review'/(
                            datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+side)
                        report_folder.mkdir(parents=True)
                        samples=[]
                        def remember(label, source_frame=None, footer=False):
                            image=frame if source_frame is None else source_frame
                            x,y,right,bottom=map(round,state[2])
                            if footer:
                                bottom=round(image.shape[0]*.954)
                            crop=image[y:bottom,x:right]
                            if not crop.size:
                                return
                            scale=min(1,960/max(crop.shape[:2]))
                            if scale<1:
                                crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                            sample_id=f'{side}{len(samples)+1}'
                            path=report_folder/f'{sample_id}.jpg'
                            if cv2.imwrite(str(path),crop):
                                samples.append({'id':sample_id,'label':label,'path':path,
                                                'text':'；'.join(state[9])[:700] if source_frame is None else ''})
                        last_step='初始预览'
                        for kind, value, name in route:
                            remember(last_step)
                            last_step=name
                            publish(f'{side} · {name}')
                            if kind=='explainer':
                                if side=='A':
                                    play=r'(?:[▶▷►>]\s*)?Play\s*Explainer'
                                    try:
                                        state[4](play)
                                    except RuntimeError:
                                        evidence.append('A · 待复核：没有唯一识别 Play Explainer。')
                                        continue
                                    initial_preview=frame
                                    x,y,right,bottom=map(round,state[2])
                                    preview_patch=(x,y,right-x,bottom-y)
                                    changed=False
                                    click(lambda data: data[4](play),quick=True)
                                    park(frame.shape)
                                    for interval,stage in ((3,'开场'),(8,'流程'),(14,'后段')):
                                        mouse.wait(interval)
                                        frame,state=observe()
                                        changed |= not patches_match(initial_preview,frame,preview_patch,limit=1)
                                        remember(f'Play Explainer 后：{stage}')
                                    if not changed:
                                        evidence.append('A · 待复核：点击后没有确认到可见的播放变化。')
                                    elif patches_match(initial_preview,frame,preview_patch,limit=1):
                                        evidence.append('A · 播放画面发生变化，随后恢复到初始预览。')
                                        continue
                                    back=r'Back to (?:Start|Beginning)|Return to (?:Start|Beginning)'
                                    try:
                                        state[4](back)
                                    except RuntimeError:
                                        evidence.append('A · 待复核：未找到明确的返回起点控件，保留当前预览。')
                                        continue
                                    click(lambda data: data[4](back),quick=True)
                                    park(frame.shape)
                                    mouse.wait(1)
                                    frame,state=observe()
                                    remember('尝试返回开场后')
                                    if patches_match(initial_preview,frame,preview_patch,limit=1):
                                        evidence.append('A · 已返回初始预览。')
                                    else:
                                        evidence.append('A · 待复核：返回后未确认恢复初始预览。')
                                    continue
                                from arena_text import explainer_pager
                                page,buttons=explainer_pager(detector,frame,state[2])
                                if not page:
                                    evidence.append('B · 待复核：未确认讲解页码，未点翻页控件。')
                                    continue
                                start,total=page
                                remember(f'B 初始第 {start}/{total} 页',footer=True)
                                targets=(*range(start-1,0,-1),*range(2,total+1),*range(total-1,start-1,-1))
                                def read_pager():
                                    nonlocal frame,state
                                    frame,state=observe()
                                    return explainer_pager(detector,frame,state[2])
                                def press_pager(box,verify):
                                    mouse.click_box(box,frame.shape,before_press=verify,quick=True)
                                    park(frame.shape)
                                    mouse.wait(1.5)
                                def record_page(label,observed):
                                    number,count=observed
                                    remember(f'{label} 后第 {number}/{count} 页',footer=True)
                                    evidence.append(f'B · {label} 后确认第 {number}/{count} 页。')
                                failure=walk_explainer_pages(page,buttons,targets,read_pager,press_pager,record_page)
                                if failure:
                                    evidence.append(f'B · 待复核：{failure}')
                                else:
                                    evidence.append(f'B · 已返回初始第 {start}/{total} 页。')
                                continue
                            if kind=='discovered':
                                tried=set()
                                for _ in range(4):
                                    candidates=[label for label in preview_candidates(full_prompt,criteria,state[9])
                                                if label not in tried]
                                    if not candidates:
                                        break
                                    label=candidates[0]
                                    tried.add(label)
                                    pattern=r'\s+'.join(map(re.escape,label.split()))
                                    click(lambda data: data[4](pattern),quick=True)
                                    park(frame.shape)
                                    mouse.wait(3)
                                    frame,state=observe()
                                    remember(f'点击 {label} 后')
                                    evidence.append(f'{side} · 已试 {label} 并保存操作后画面。')
                                continue
                            if kind == 'flight':
                                import cv2
                                folder=Path(__file__).resolve().parent/'artifacts'/'arena_flight'/(
                                    datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+side)
                                folder.mkdir(parents=True)
                                observation={'side':side,'identity':state[0],'samples':[],
                                             'keys_sent':False,'restart_clicked':False}
                                def capture(label):
                                    x,y,right,bottom=map(round,state[2])
                                    if not cv2.imwrite(str(folder/f'{label}.png'),frame[y:bottom,x:right]):
                                        raise RuntimeError('未能保存试飞画面。')
                                    observation['samples'].append({'stage':label,'visible_text':state[9]})
                                    remember(label)
                                capture('before')
                                advertised=' '.join(state[9])+' '+full_prompt
                                movement=(38,40) if re.search(r'\barrows?\b|arrow keys',advertised,re.I) else (
                                    (ord('W'),ord('S')) if re.search(r'\bWASD\b',advertised,re.I) else ())
                                start=r'Start\s*(?:Flight|Game)|Play\s*Now|Play|Start'
                                retry=r'(?:Restart|Play\s*Again|Try\s*Again|Fly\s*Again|Retry)(?:\s*Flight)?'
                                for pattern in (start,retry):
                                    try:
                                        state[4](pattern)
                                    except RuntimeError:
                                        continue
                                    click(lambda data: data[4](pattern),quick=True)
                                    park(frame.shape)
                                    observation['start_clicked']=True
                                    mouse.wait(1)
                                    frame,state=observe()
                                    break
                                capture('after_start')
                                if observation.get('start_clicked') and movement:
                                    for code in movement:
                                        extended=int(code in (38,40))
                                        mouse.check()
                                        u.keybd_event(code,0,extended,0)
                                        try:
                                            event.wait(.3)
                                        finally:
                                            u.keybd_event(code,0,extended|2,0)
                                    observation['keys_sent']=True
                                for index,delay in enumerate((2,6,12),1):
                                    mouse.wait(delay)
                                    frame,state=observe()
                                    capture(f'flight_{index}')
                                try:
                                    state[4](retry)
                                except RuntimeError:
                                    pass
                                else:
                                    click(lambda data: data[4](retry),quick=True)
                                    park(frame.shape)
                                    mouse.wait(2)
                                    frame,state=observe()
                                    capture('after_restart')
                                    observation['restart_clicked']=True
                                observation['criteria']=[{'criterion':row,'suggestion':suggestion,'reason':reason}
                                    for row in criteria for suggestion,reason in [flight_suggestion(row,observation)]]
                                (folder/'report.json').write_text(json.dumps(observation,ensure_ascii=False,indent=2),encoding='utf-8')
                                evidence.append(f'{side} · 试飞记录及逐项建议：{folder/"report.json"}')
                                continue
                            if kind == 'review_tab':
                                click(lambda data: data[7](r'(?:[<>/]+\s*)?'+re.escape(value)),quick=True)
                                park(frame.shape)
                                mouse.wait(1)
                                frame,state=observe()
                                evidence.append(f'{side} · {name}：已切换到 {value}，请核对当前画面。')
                                continue
                            if kind == 'attention_prompt':
                                import cv2
                                try:
                                    state[4](value)
                                except RuntimeError:
                                    if name != '事实回忆':
                                        evidence.append(f'{side} · {name}：未唯一识别对应样例，未用旧提示代跑。')
                                        continue
                                    try:
                                        state[4](r'The capital of France is')
                                    except RuntimeError:
                                        evidence.append(f'{side} · 未核实巴黎提示，未点击 Generate。')
                                        continue
                                else:
                                    click(lambda data: data[4](value),quick=True)
                                    park(frame.shape)
                                    mouse.wait(.5)
                                    frame,state=observe()
                                generate=r'(?:[▶▷►>]\s*)?Generate'
                                try:
                                    state[4](generate)
                                except RuntimeError:
                                    evidence.append(f'{side} · {name}：Generate 未唯一识别。')
                                    continue
                                click(lambda data: data[4](generate),quick=True)
                                park(frame.shape)
                                folder=Path(__file__).resolve().parent/'artifacts'/'arena_attention'/(
                                    datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+side)
                                folder.mkdir(parents=True)
                                x,y,right,bottom=map(round,state[2])
                                for index,delay in enumerate((2,15)):
                                    mouse.wait(delay)
                                    frame,state=observe()
                                    cv2.imwrite(str(folder/f'preview_{index+1}.png'),frame[y:bottom,x:right])
                                    remember(f'{name} · 第 {index+1} 次观察')
                                evidence.append(f'{side} · {name}：已运行并记录两次画面；输出与热图真实性待复核。记录：{folder}')
                                continue
                            if kind == 'video_cube':
                                import cv2
                                report = {'side': side, 'identity': state[0], 'entry_clicked': False}
                                try:
                                    state[4](r'Enter\s*Experience')
                                except RuntimeError:
                                    pass  # Some previews start on their own.
                                else:
                                    click(lambda data: data[4](r'Enter\s*Experience'), quick=True)
                                    park(frame.shape)
                                    report['entry_clicked'] = True
                                    mouse.wait(1)
                                    frame, state = observe()
                                folder = Path(__file__).resolve().parent/'artifacts'/'arena_video_cube'/(
                                    datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+side)
                                folder.mkdir(parents=True)
                                x,y,right,bottom = map(round,state[2])
                                started = time.monotonic()
                                report['samples'] = []
                                for index in range(9):
                                    if index:
                                        mouse.wait(max(0,started+index*4-time.monotonic()))
                                    sample, _ = grab(hwnd)
                                    mouse.check_context()
                                    if sample.shape != frame.shape or selected_response(sample,state[1]) != side:
                                        raise RuntimeError('观察期间 A/B 页签或窗口变化，已停止。')
                                    filename = f'preview_{index:02d}.png'
                                    if not cv2.imwrite(str(folder/filename),sample[y:bottom,x:right]):
                                        raise RuntimeError('未能保存立方体观察画面。')
                                    if index in (2,5,8):
                                        remember(f'立方体第 {index+1} 张分时画面',sample)
                                    report['samples'].append({'file':filename,'seconds':round(time.monotonic()-started,2)})
                                report['face_count_and_loop'] = '待根据分时画面和源码复核'
                                frame,state = observe()
                                click(lambda data: data[7](r'(?:[<>/]+\s*)?Files'), quick=True)
                                park(frame.shape)
                                mouse.wait(1)
                                frame,state = observe()
                                def read_panel():
                                    lx,ly,rx,by=map(round,state[2])
                                    crop=frame[ly:by,lx:rx]
                                    enlarged=cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
                                    return '\n'.join(line for _,line,score in detector.ui_lines(enlarged,max_aspect=100)
                                                     if score>=.70)
                                listing=read_panel()
                                report['files_text']=listing
                                report['html_entries']=sorted(set(re.findall(r'\b[\w.-]+\.html?\b',listing,re.I)))
                                report['relative_video_references']=[]
                                # A file link may download rather than open a
                                # preview. Only use source already visible here.
                                if re.search(r'<(?:!doctype|html|script|video)\b',listing,re.I):
                                    report['relative_video_references']=sorted(set(re.findall(
                                        r"""['"]((?:\./)?data/v[123]\.mp4)['"]""",listing,re.I)))
                                report['single_html_check']='待核实完整文件列表及源码'
                                report['source_check'] = ('已读到三个相对视频路径' if
                                    len({path.removeprefix('./').lower() for path in report['relative_video_references']})==3
                                    else '未核实源码中的三个相对视频路径')
                                (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
                                count=len(report['html_entries'])
                                evidence.append(f'{side} · 已保存 9 张分时画面；Files 读到 {count} 个 HTML 条目；{report["source_check"]}。报告：{folder}')
                                remember('Files 文件列表')
                                click(lambda data: data[7](r'(?:[<>/]+\s*)?Preview'),quick=True)
                                park(frame.shape)
                                mouse.wait(1)
                                frame,state=observe()
                                continue
                            if kind == 'observe':
                                mouse.wait(value)
                                frame, state = observe()
                                visible='；'.join(state[9][:12])
                                evidence.append(f'{side} · {name}（停留 {value} 秒）'+
                                                (f'。画面读到：{visible}' if visible else '。未读到可核实文字。'))
                                continue
                            if kind == 'scroll':
                                x,y,right,bottom = state[2]
                                mouse.scroll(frame.shape, down=value, point=((x+right)/2,(y+bottom)/2))
                                frame, state = observe()
                                evidence.append(f'{side} · 已操作滚轮：{name}')
                                continue
                            try:
                                state[4](value)
                            except RuntimeError:
                                evidence.append(f'{side} · 跳过{name}（未唯一识别）')
                                continue
                            try:
                                click(lambda data, pattern=value: data[4](pattern), quick=True)
                            except RuntimeError as exc:
                                if not str(exc).startswith(('无法唯一定位 ', '按钮位置已变化')):
                                    raise
                                evidence.append(f'{side} · 跳过{name}（复核未通过）')
                                park(frame.shape)
                                frame, state = observe()
                                continue
                            park(frame.shape)
                            mouse.wait(.7)
                            evidence.append(f'{side} · 已点{name}，待核对效果')
                            frame, state = observe()
                        remember(last_step)
                        if event.is_set():
                            raise RuntimeError('试用已停止，未生成评分建议。')
                        publish(f'{side} · 正在本机分析分时画面…')
                        references=[]
                        if input_folder is not None:
                            for index,path in enumerate(sorted(input_folder.glob('*.png'))[:2],1):
                                references.append({'id':f'R{index}','label':path.name,'path':path,
                                                   'text':'','reference':True})
                        try:
                            assessments=assess_preview(full_prompt,criteria,samples,evidence,references)
                        except (OSError,TypeError,ValueError,KeyError) as exc:
                            assessments=validate_findings(criteria,samples,{})
                            evidence.append(f'{side} · 本机视觉分析未完成：{type(exc).__name__}')
                        report=report_folder/'report.json'
                        report.write_text(json.dumps({'side':side,'identity':state[0],
                            'criteria':assessments,'actions':evidence,
                            'reference_images':[str(sample['path']) for sample in references],
                            'samples':[{**sample,'path':sample['path'].name} for sample in samples]},
                            ensure_ascii=False,indent=2),encoding='utf-8')
                        evidence.append(f'{side} · 逐项建议报告：{report}')
                    def key(code):
                        mouse.check()
                        u.keybd_event(code, 0, 1 if code in range(37, 41) else 0, 0)
                        try:
                            event.wait(.12)
                        finally:
                            u.keybd_event(code, 0, 3 if code in range(37, 41) else 2, 0)
                    if action in ('A','B'):
                        if selected_response(frame, state[1]) != action:
                            click(lambda data: data[1][action], tab=True, quick=True)
                            park(frame.shape)
                    if action == 'control':
                        click(lambda data: data[4](re.escape(expected.strip())))
                    if action == 'look':
                        mouse.wait(14)
                    if action == 'point':
                        px, py = map(round, point)
                        box = (px-6, py-6, 12, 12)
                        x, y, right, bottom = state[2]
                        if not (x+10 < px < right-10 and y+10 < py < bottom-10):
                            raise RuntimeError('只允许点击作品预览内的位置。')
                        if not patches_match(expected, frame, box):
                            raise RuntimeError('该位置的画面已变化，请重新抓图。')
                        def recheck_point():
                            mouse.check_context()
                            current, _ = grab(hwnd)
                            if not patches_match(frame, current, box, limit=20):
                                raise RuntimeError('点击前目标画面变化，已停止。')
                        mouse.click_box((px-1,py-1,2,2), frame.shape, before_press=recheck_point, quick=True)
                    if action == 'dice':
                        click(lambda data: data[4](r'(?:Shake\s*Cup!?|Roll\s*(?:Dice|Unheld\s*Dice|\(\d+\s*left\))?)'))
                        mouse.wait(.8)
                    if action == 'drag':
                        start, end, original = expected
                        x, y, right, bottom = state[2]
                        if any(not (x+5 < px < right-5 and y+5 < py < bottom-5) for px, py in (start, end)):
                            raise RuntimeError('拖放的起点和终点必须都在作品预览内。')
                        px, py = map(round, start)
                        if frame.shape != original.shape or not patches_match(original, frame, (px-8, py-8, 16, 16)):
                            raise RuntimeError('拖放起点画面已变化，请重新读取。')
                        mouse.move(start, frame.shape, quick=True)
                        mouse.check()
                        u.mouse_event(0x0002, 0, 0, 0, 0)
                        try:
                            # While the left button is held, check_context keeps
                            # the same window and geometry without mistaking our
                            # own button for manual mouse input.
                            for index in range(1, 13):
                                mouse.check_context()
                                ratio = index / 12
                                point = tuple(a+(b-a)*ratio for a,b in zip(start,end))
                                screen = mouse.screen_point(point, frame.shape)
                                if not visible_at(hwnd, W.POINT(*screen)):
                                    raise RuntimeError('拖放路径被遮挡，已停止。')
                                u.SetCursorPos(*screen)
                                if event.wait(.035):
                                    break
                        finally:
                            u.mouse_event(0x0004, 0, 0, 0, 0)
                    if action == 'key':
                        key(expected)
                    if action in ('down','up'):
                        x,y,right,bottom = state[2]
                        mouse.scroll(frame.shape, down=action == 'down', point=((x+right)/2,(y+bottom)/2))
                    if action not in ('bind','read') and not route:
                        mouse.wait(1 if action in ('A','B') else .3)
                        frame, state = observe()
                        if action in ('A','B') and selected_response(frame, state[1]) != action:
                            raise RuntimeError(f'未能确认切换到作品 {action}。')
                    result = (frame, state)
                    message = ('已识别评审页。可直接切换和试用 A/B。' if action == 'bind'
                               else '操作完成，请查看作品预览。')
                except Exception as exc:
                    message = str(exc)
                    if report_folder is not None:
                        report=report_folder/'report.json'
                        if not report.exists():
                            try:
                                partial={row:{'suggestion':'待复核','reason':f'试用停止：{message}'}
                                         for row in criteria}
                                report.write_text(json.dumps({'side':action[-1],'criteria':partial,
                                    'actions':evidence,'failure':message,
                                    'samples':[{**sample,'path':sample['path'].name} for sample in samples]},
                                    ensure_ascii=False,indent=2),encoding='utf-8')
                            except OSError:
                                pass
                            else:
                                evidence.append(f'{action[-1]} · 逐项建议报告：{report}')
                app.root.after(0, lambda: finish(hwnd, result, message, action, expected, evidence))
            threading.Thread(target=work, daemon=True).start()
        app.root.after(120, launch)

    def finish(hwnd, result, message, action=None, expected=None, evidence=()):
        nonlocal running, bound, displayed, current_side, full_prompt, compare_pending, reference_folder
        running = False
        app.arena_event = None
        app.root.deiconify()
        status.set(message)
        app.status.set(message)
        if action and action.startswith('auto'):
            actions.extend(evidence)
            if result is None:
                actions.append(f'{action[-1]} · 中止：{message}')
            current_side = action[-1] if evidence else '未标记'
        if result is not None:
            frame, state = result
            if action in ('bind','read') and not same_question_for_review(state[0]):
                records.clear()
                findings.clear()
                actions.clear()
                review_rows.clear()
                current_side = '未标记'
                full_prompt = ''
                reference_folder = None
            for criterion in [*state[6], *(evidence[1:] if action == 'read' else ())]:
                number = re.match(r'^\d+', criterion).group()
                match=next((i for i,row in enumerate(review_rows)
                            if re.match(r'^\d+',row).group()==number),None)
                if match is None:
                    review_rows.append(criterion)
                elif len(criterion)>len(review_rows[match]):
                    review_rows[match]=criterion
            review_rows.sort(key=lambda row:int(re.match(r'^\d+',row).group()))
            if action == 'read':
                full_prompt = evidence[0]
                profile.set(review_profile(full_prompt,review_rows,state[8]))
                refresh_plan()
                status.set('已识别需求和评审标准。可直接试用 A/B。')
            elif action == 'bind':
                profile.set(review_profile(state[3],state[6],state[8]))
                refresh_plan()
            if action in ('A','B'):
                current_side = action
            if action in ('A','B','down','up','dice','drag','point','key','look','control'):
                name = expected if action == 'control' else {
                    'A': '切换到 A', 'B': '切换到 B', 'down': '下滚预览', 'up': '上滚预览',
                    'dice': '掷骰', 'drag': '预览拖放', 'point': '点选预览位置',
                    'key': '发送预览按键', 'look': '观察预览 14 秒'
                }[action]
                actions.append(f'{current_side} · {name}（请核对效果）')
            bound = (hwnd,state[0],frame.shape)
            image = Image.fromarray(frame[:,:,::-1])
            image.thumbnail((600, 265))
            displayed = (frame, image.size, state)
            thumbnail.image = ImageTk.PhotoImage(image)
            thumbnail.configure(image=thumbnail.image)
            prompt_box.delete('1.0','end')
            prompt_box.insert('1.0',full_prompt or state[3])
        history.set('最近操作  ' + ' → '.join(actions[-3:]) if actions else '')
        if action in ('autoA','autoB'):
            for item in evidence:
                _, separator, path=item.partition('试飞记录及逐项建议：')
                if separator:
                    data=json.loads(Path(path).read_text(encoding='utf-8'))
                    findings[action[-1]]={row['criterion']:row for row in data['criteria']}
                _, separator, path=item.partition('逐项建议报告：')
                if separator:
                    data=json.loads(Path(path).read_text(encoding='utf-8'))
                    existing=findings.get(action[-1],{})
                    findings[action[-1]]={row:(existing.get(row,value)
                        if value['suggestion']=='待复核' and not value['reason'].startswith('未核验') else value)
                        for row,value in data['criteria'].items()}
        if action in ('autoA','autoB') and review_rows:
            side=action[-1]
            if side not in findings:
                stopped=f'试用停止：{message}' if result is None else '试用动作已记录，尚无足够证据给出明确评分。'
                findings[side]={}
                for row in review_rows:
                    suggestion,reason=(explainer_suggestion(row,evidence)
                        if profile.get()=='论文动画讲解' else ('待复核',stopped))
                    if result is None and profile.get()=='论文动画讲解':
                        reason=f'{reason} {stopped}'
                    findings[side][row]={'suggestion':suggestion,'reason':reason}
            if action=='autoB' or result is None:
                show_review()
        if action == 'autoA' and result is not None:
            reference_folder=next((Path(item.split('：',1)[1]) for item in evidence
                                   if item.startswith('输入素材记录：')),reference_folder)
        if compare_pending and action in ('bind','read','autoA'):
            following=next_review_stage(action,result is not None,event.is_set())
            compare_pending=following in ('read','autoA')
            if following:
                begin(following)
                if not running:
                    compare_pending=False

    review_identity = None
    def same_question_for_review(identity):
        nonlocal review_identity
        same = review_identity is not None and same_question(review_identity, identity)
        review_identity = identity
        return same

    def choose_preview_point(event):
        if displayed is None or bound is None:
            return
        original, size, state = displayed
        shape = original.shape
        point = (event.x*shape[1]/size[0], event.y*shape[0]/size[1])
        x, y, right, bottom = state[2]
        if not (x+10 < point[0] < right-10 and y+10 < point[1] < bottom-10):
            drag_points.clear()
            status.set('只操作中间作品预览。右侧标准和评分可在原网页查看。')
            return
        if drag_points:
            drag_points.append(point)
            if len(drag_points) == 2:
                status.set('已选起点，请点拖放终点。')
                return
            _, start, end = drag_points
            drag_points.clear()
            begin('drag', expected=(start, end, original))
            return
        begin('point', point, original)
    thumbnail.bind('<Button-1>', choose_preview_point)
    for title, action in [('查看 A','A'),('查看 B','B'),('完整需求','read')]:
        ttk.Button(bar, text=title, command=lambda a=action: begin(a)).pack(side='left')
    def start_review():
        nonlocal compare_pending
        if running:
            return
        compare_pending = True
        begin('bind')
        if not running:
            compare_pending = False
    ttk.Button(bar, text='对照建议', command=lambda: show_review()).pack(side='left')
    workflow = ttk.Frame(window)
    workflow.pack(fill='x', padx=8)
    ttk.Label(workflow, text='试用类型').pack(side='left')
    profile_choice = ttk.Combobox(workflow, textvariable=profile, values=tuple(PLAYBOOKS),
                                  state='readonly', width=12)
    profile_choice.pack(side='left', padx=6)
    plan_step.pack(in_=workflow, side='left')
    def show_step(*_):
        for widget in plan_buttons.winfo_children():
            widget.destroy()
        index = plan_step.current()
        if index < 0:
            return
        _, instructions, labels = PLAYBOOKS[profile.get()][index]
        guide.set(instructions)
        for label in labels:
            ttk.Button(plan_buttons, text=label, command=lambda text=label: begin('control', expected=text)).pack(side='left')
    def refresh_plan(*_):
        plan_step.configure(values=[name for name, _, _ in PLAYBOOKS[profile.get()]])
        plan_step.current(0)
        show_step()
    profile_choice.bind('<<ComboboxSelected>>', refresh_plan)
    plan_step.bind('<<ComboboxSelected>>', show_step)
    ttk.Label(window, textvariable=guide, wraplength=670).pack(anchor='w', padx=8, pady=4)
    plan_buttons.pack(fill='x', padx=8)
    refresh_plan()
    controls = ttk.Frame(window)
    controls.pack(fill='x', padx=8)
    ttk.Label(controls, text='预览内按钮原文').pack(side='left')
    ttk.Entry(controls, textvariable=target_text, width=20).pack(side='left', padx=4)
    ttk.Button(controls, text='识别并点击', command=lambda: begin('control', expected=target_text.get())
               if target_text.get().strip() else None).pack(side='left')
    ttk.Button(controls, text='掷骰', command=lambda: begin('dice')).pack(side='left')
    def arm_drag():
        if not running and bound is not None:
            drag_points[:] = [True]
            status.set('请在作品预览截图内依次点拖放起点和终点。')
    ttk.Button(controls, text='预览拖放', command=arm_drag).pack(side='left')
    review_panel = ttk.Frame(window)
    def show_review():
        open_criteria(review_panel, review_rows, records, actions, findings)
        review_panel.pack(fill='x', padx=8, before=thumbnail)
    navigation = ttk.Frame(window)
    navigation.pack(fill='x', padx=8)
    for title, action in [('预览下滚','down'),('预览上滚','up'),('观察 14 秒','look')]:
        ttk.Button(navigation, text=title, command=lambda item=action: begin(item)).pack(side='left')
    key_codes = {'←': 37, '↑': 38, '→': 39, '↓': 40, 'P': 80, 'W': 87, 'Esc': 27, '空格': 32}
    key_choice = ttk.Combobox(navigation, state='readonly', values=tuple(key_codes), width=6)
    key_choice.current(0)
    key_choice.pack(side='left', padx=(6, 0))
    ttk.Button(navigation, text='向预览发送键', command=lambda: begin('key', expected=key_codes[key_choice.get()])).pack(side='left')
    ttk.Label(window, textvariable=history, wraplength=670).pack(pady=4)
    ttk.Button(window, text='在本机浏览器翻译已读需求', command=lambda: translation_page(
        prompt_box.get('1.0','end-1c')) if bound else None).pack(pady=4)
    app.arena_reload = start_review
    app.arena_reload()
