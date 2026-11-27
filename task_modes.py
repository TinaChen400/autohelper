"""Explicit task profiles and a separate, human-reviewed conversation worksheet."""
import json
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

LEGACY = '原有音频评估 · 自动流程'
CONVERSATION = '双人对话 A/B · 自动听评与提交'
ARENA = 'A/B 交付物评审 · 自动试用'
MODES = (LEGACY, CONVERSATION, ARENA)
QUESTIONS = (
    ('responsiveness', '对另一位说话者的回应', '情绪、能量、语速、语气是否自然回应对方刚说的话；单人广告不适用。'),
    ('naturalness', '对话自然度', '整段是否像两位真人在互相交谈。'),
    ('overall', '整体偏好', '综合考虑，你更喜欢听哪段对话。'),
    ('human_a', 'Conversation A：真人或 AI', '独立判断 A；两段都可能是真人，也都可能是 AI。'),
    ('human_b', 'Conversation B：真人或 AI', '独立判断 B，不由 A 的答案推导。'),
)


def validate_review(heard_a, heard_b, answers, reference, pronunciation, single):
    if not (heard_a and heard_b):
        raise ValueError('请完整听完 A 和 B 后，再保存评价。')
    active = {'naturalness', 'overall', 'human_a', 'human_b'}
    if reference: active.add('speaker')
    if pronunciation: active.add('pronunciation')
    if not single: active.add('responsiveness')
    for key in active:
        allowed = ('真人', 'AI') if key.startswith('human_') else ('A', 'B', 'Both Good', 'Both Bad')
        if key == 'speaker': allowed += ('N/A（参考无法播放）',)
        if answers.get(key) not in allowed:
            raise ValueError('请逐项完成适用问题；只有音色相似度允许参考无法播放的 N/A。')
    return {key: answers[key] if key in active else '不适用' for key in ('speaker', 'pronunciation', *(q[0] for q in QUESTIONS))}


def open_conversation_review(app):
    previous = getattr(app, 'conversation_window', None)
    if previous is not None and previous.winfo_exists():
        previous.lift(); return
    window = tk.Toplevel(app.root)
    app.conversation_window = window
    window.title('双人对话 A/B · 人工辅助评估')
    window.geometry('860x900')
    canvas = tk.Canvas(window, highlightthickness=0)
    bar = ttk.Scrollbar(window, command=canvas.yview)
    bar.pack(side='right', fill='y'); canvas.pack(fill='both', expand=True)
    canvas.configure(yscrollcommand=bar.set)
    body = ttk.Frame(canvas, padding=18)
    item = canvas.create_window((0, 0), window=body, anchor='nw')
    body.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>', lambda e: canvas.itemconfigure(item, width=e.width))
    ttk.Label(body, text='完整听完 A、B，按每个问题分别评价双方的整段对话。', wraplength=770).pack(anchor='w')
    ttk.Label(body, text='在网页播放音频。先绑定当前题，再完整收听并选择五项答案；回填后核验并点击网页提交。\n只有真正无法区分时才选 Both Good / Both Bad；声音不自然仍应评价。', wraplength=770).pack(anchor='w', pady=8)
    identity = tk.StringVar()
    ttk.Label(body, text='题目编号 / 备注').pack(anchor='w')
    ttk.Entry(body, textvariable=identity).pack(fill='x')
    heard = [tk.BooleanVar(value=False), tk.BooleanVar(value=False)]
    for label, var in zip(('已完整听完 A', '已完整听完 B'), heard):
        ttk.Checkbutton(body, text=label, variable=var).pack(anchor='w')
    reference, pronunciation, single = [tk.BooleanVar(value=False) for _ in range(3)]
    answers = {}
    boxes = {}
    def update():
        applicable = {'speaker': reference.get(), 'pronunciation': pronunciation.get(), 'responsiveness': not single.get()}
        for key, enabled in applicable.items():
            if key in boxes: boxes[key].configure(state='readonly' if enabled else 'disabled')
        save.configure(state='normal' if all(v.get() for v in heard) else 'disabled')
    for key, title, help_text in QUESTIONS:
        ttk.Label(body, text=title).pack(anchor='w', pady=(10, 0))
        ttk.Label(body, text=help_text, wraplength=770).pack(anchor='w')
        answers[key] = tk.StringVar()
        options = ('真人', 'AI') if key.startswith('human_') else ('A', 'B', 'Both Good', 'Both Bad')
        if key == 'speaker': options += ('N/A（参考无法播放）',)
        boxes[key] = ttk.Combobox(body, textvariable=answers[key], values=options, state='readonly')
        boxes[key].pack(fill='x')
    status = tk.StringVar()
    bound = [None]
    submitted = [False]
    busy = [False]
    def background(action):
        if busy[0]: return
        try: hwnd = app.select_window()
        except RuntimeError as exc:
            status.set(str(exc)); return
        busy[0] = True
        window.withdraw()
        import threading
        app.cancel = threading.Event()
        def work():
            try:
                app.activate(hwnd)
                from dynamic_app import grab
                from vision import Detector
                from human_mouse import HumanMouse
                from conversation_form import checked_screen, fill_and_submit
                detector = getattr(app, 'detector', None)
                if detector is None:
                    detector = Detector(); app.detector = detector
                mouse = HumanMouse(hwnd, app.cancel)
                if action == 'bind':
                    image = grab(hwnd)[0]
                    screen = checked_screen(detector, image)
                    mouse.wait(.3)
                    from conversation_form import check_bound
                    second = grab(hwnd)[0]
                    check_bound((image, screen), second, checked_screen(detector, second))
                    bound[0] = (second, checked_screen(detector, second))
                    message = '已绑定当前评分页。请保持页面位置，完整收听 A/B 后选择五项。'
                else:
                    def attempt():
                        submitted[0] = True
                        folder = Path(__file__).resolve().parent / 'artifacts' / 'conversation_reviews'
                        folder.mkdir(parents=True, exist_ok=True)
                        path = folder / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_submit.json')
                        path.write_text(json.dumps({'answers': payload, 'state': 'submit_attempted_outcome_unknown'}, ensure_ascii=False, indent=2), encoding='utf-8')
                    message = fill_and_submit(detector, lambda: grab(hwnd)[0], mouse, bound[0], payload, attempt)
            except Exception as exc:
                message = str(exc)
            def done():
                busy[0] = False
                window.deiconify()
                status.set(message)
            app.root.after(0, done)
        threading.Thread(target=work, daemon=True).start()
    def bind():
        bound[0] = None
        submitted[0] = False
        for value in answers.values(): value.set('')
        for value in heard: value.set(False)
        background('bind')
    payload = {}
    def submit():
        if submitted[0]:
            status.set('本题已尝试提交，请核对网页；新题请重新绑定。'); return
        if bound[0] is None:
            status.set('请先绑定当前题，再收听和评分。'); return
        try:
            payload.clear()
            payload.update(validate_review(*(v.get() for v in heard), {k:v.get() for k,v in answers.items()}, False, False, False))
        except ValueError as exc:
            status.set(str(exc)); return
        background('submit')
    ttk.Button(body, text='绑定当前题（清空旧答案）', command=bind).pack(anchor='w', pady=8)
    ttk.Button(body, text='回填五项并提交 Submit ratings', command=submit).pack(anchor='w', pady=8)
    window.protocol('WM_DELETE_WINDOW', lambda: (app.cancel.set(), window.destroy()) if busy[0] else window.destroy())
    def store():
        try:
            result = validate_review(*(v.get() for v in heard), {k: v.get() for k, v in answers.items()}, reference.get(), pronunciation.get(), single.get())
            folder = Path(__file__).resolve().parent / 'artifacts' / 'conversation_reviews'
            folder.mkdir(parents=True, exist_ok=True)
            now = datetime.now()
            path = folder / (now.strftime('%Y%m%d_%H%M%S_%f') + '.json')
            path.write_text(json.dumps({'task_mode': 'two_person_conversation', 'source': 'human_review', 'created_at': now.astimezone().isoformat(), 'question': identity.get(), 'heard_in_full': {'A': True, 'B': True}, 'has_reference': reference.get(), 'has_pronunciation': pronunciation.get(), 'single_narrator': single.get(), 'answers': result}, ensure_ascii=False, indent=2), encoding='utf-8')
            status.set('已保存：' + str(path))
        except (ValueError, OSError) as exc:
            messagebox.showerror('尚未保存', str(exc), parent=window)
    save = ttk.Button(body, text='保存本地评价记录', command=store)
    save.pack(anchor='w', pady=16)
    ttk.Label(body, textvariable=status, wraplength=770).pack(anchor='w')
    for var in heard: var.trace_add('write', lambda *_: update())
    update()


def route_selected_mode(app):
    if getattr(app, 'task_mode', None) is None or app.task_mode.get() == LEGACY:
        return False
    if app.local_work_pending() or getattr(app, 'cycle_observer', None):
        app.status.set('请先暂停原有自动流程，等待后台退出后再切换任务。')
        return True
    if app.task_mode.get() == ARENA:
        from arena_native import open_arena
        open_arena(app)
        return True
    if app.task_mode.get() != CONVERSATION:
        app.status.set('未知任务模式，未套用对话题流程；请明确选择任务模式。')
        return True
    from conversation_auto import start_conversation
    try:
        start_conversation(app)
    except RuntimeError as exc:
        app.status.set(str(exc))
    return True
