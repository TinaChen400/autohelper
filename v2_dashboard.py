"""V2-only compact dashboard; original dashboard and workflow remain intact."""
import sys
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

PRODUCTION='正式连续'
TEST='测试回填'


def configure_execution(app,mode,*,initial=False):
    """Submission policy is distinct from the website Timer protection flag."""
    future=getattr(app,'task_future',None)
    if not initial and (app.local_work_pending() or future is not None and not future.done()):
        return False
    testing=mode==TEST
    app.conversation_test_before_submit=testing
    app.conversation_auto_submit=not testing
    if not initial or getattr(app,'question_limit',None) is None:
        app.question_limit=1 if testing else None
    app.conversation_continuous=not testing
    # Submission mode must not change the independent website Timer policy.
    return True


def short_status(text):
    if text.startswith('测试已暂停；'):
        return '助手已停止 · 录音和结果已保留'
    if text.startswith('GPU OCR 已预热'):
        return '识别资源已就绪'
    return text if len(text)<=145 else text[:142]+'…'


def build_dashboard(app):
    from compact_ui import CONVERSATION_ROWS
    from task_modes import CONVERSATION,LEGACY,ARENA,MODES
    root=app.root
    for widget in root.winfo_children():widget.destroy()
    root.title('向日葵助手 · V2 独立版 · 宽松文案')
    root.geometry('570x560');root.minsize(520,500)
    style=ttk.Style(root);style.theme_use('clam')
    style.configure('.',font=('Microsoft YaHei UI',9),background='#f3f5f9',foreground='#25324a')
    style.configure('TButton',padding=(5,3))
    style.configure('Primary.TButton',padding=(7,4),background='#315fe8',foreground='white')
    style.map('Primary.TButton',background=[('disabled','#a8b5d6'),('active','#244ed0')])
    style.configure('Stop.TButton',padding=(5,3),foreground='#a52e3b')
    style.configure('Treeview',rowheight=22,background='white',fieldbackground='white')
    root.configure(background='#f3f5f9')
    shell=ttk.Frame(root,padding=8);shell.pack(fill='both',expand=True)
    app.v2_shell=shell
    header=ttk.Frame(shell);header.pack(fill='x',pady=(0,5))
    ttk.Label(header,text='答题助手 V2',font=('Microsoft YaHei UI',11,'bold')).pack(side='left')
    restricted=any(flag in sys.argv for flag in ('--review-only','--conversation-direct-review','--agent-assisted-submit'))
    testing=restricted or '--conversation-test' in sys.argv
    app.v2_execution=tk.StringVar(value=TEST if testing else PRODUCTION)
    app.v2_execution_combo=ttk.Combobox(header,textvariable=app.v2_execution,values=(TEST,) if restricted else (PRODUCTION,TEST),state='readonly',width=9)
    app.v2_execution_combo.pack(side='left',padx=12)
    app.run_indicator=tk.StringVar(value='待命')
    ttk.Label(header,textvariable=app.run_indicator,foreground='#315fe8').pack(side='right')
    for label in ('窗口','题型'):
        line=ttk.Frame(shell);line.pack(fill='x',pady=2)
        ttk.Label(line,text=label,width=4).pack(side='left')
        if label=='窗口':
            app.combo=ttk.Combobox(line,state='readonly');app.combo.pack(side='left',fill='x',expand=True)
            ttk.Button(line,text='刷新',width=5,command=app.refresh).pack(side='right',padx=(5,0))
        else:
            app.task_mode=tk.StringVar(value=CONVERSATION)
            app.mode_combo=ttk.Combobox(line,textvariable=app.task_mode,values=MODES,state='readonly')
            app.mode_combo.pack(side='left',fill='x',expand=True)
    # V2 defaults to assistant-only stop, as requested. Phone alerts remain
    # enabled independently; enabling website Timer control is a separate act.
    app.test_mode_var=tk.BooleanVar(value=True)
    app.follow_tasking=tk.BooleanVar(value=False)
    app.v2_execution_hint=tk.StringVar()
    ttk.Label(shell,textvariable=app.v2_execution_hint,foreground='#657187').pack(anchor='w',pady=(3,2))
    app.v2_subtype=tk.StringVar(value='子题型：待核验')
    ttk.Label(shell,textvariable=app.v2_subtype,foreground='#315fe8').pack(anchor='w',pady=(0,2))
    actions=ttk.Frame(shell);actions.pack(fill='x',pady=(2,5))
    app.start_button=ttk.Button(actions,text='开始新一轮',style='Primary.TButton',command=app.confirmed_start)
    app.start_button.pack(side='left',fill='x',expand=True)
    from v2_controls import pause,resume
    app.pause_button=ttk.Button(actions,text='暂停',width=6,command=lambda:pause(app))
    app.continue_button=ttk.Button(actions,text='接着做',width=6,command=lambda:resume(app))
    app.stop_button=ttk.Button(actions,text='结束 · Esc',width=9,style='Stop.TButton',command=app.stop)
    for button in (app.pause_button,app.continue_button,app.stop_button):button.pack(side='left',padx=(5,0))
    for name,value in {'top_result':'尚无结果','task_type':'题型将自动识别','audio_status':'等待开始',
        'result_context':'','human_status':'','model_duration':'—','question_duration':'—',
        'question_stage':'等待开始','rationale_preview':'本题理由：等待分析。','activity_status':'待命',
        'conversation_summary':'','mode_help':''}.items():setattr(app,name,tk.StringVar(value=value))
    card=ttk.Frame(shell,padding=7,relief='solid',borderwidth=1);card.pack(fill='x')
    metric=ttk.Frame(card);metric.pack(fill='x')
    ttk.Label(metric,textvariable=app.question_stage,font=('Microsoft YaHei UI',10,'bold'),foreground='#315fe8').pack(side='left')
    ttk.Label(metric,textvariable=app.question_duration).pack(side='right')
    ttk.Label(metric,text='本题 ').pack(side='right')
    result=ttk.Frame(card);result.pack(fill='x',pady=(4,2))
    app.top_result_label=ttk.Label(result,textvariable=app.top_result,wraplength=500,font=('Microsoft YaHei UI',10,'bold'))
    app.top_result_label.pack(fill='x')
    app.v2_reason=tk.StringVar()
    reason=ttk.Label(card,textvariable=app.v2_reason,wraplength=520,justify='left');reason.pack(fill='x',pady=3)
    app.v2_status=tk.StringVar()
    status=ttk.Label(card,textvariable=app.v2_status,wraplength=520,justify='left',foreground='#657187');status.pack(fill='x',pady=(2,3))
    for widget in (reason,status,app.top_result_label):
        widget.bind('<Configure>',lambda e:e.widget.configure(wraplength=max(200,e.width)))
    model=ttk.Frame(card);model.pack(fill='x')
    ttk.Label(model,text='模型 ').pack(side='left');ttk.Label(model,textvariable=app.model_duration).pack(side='left')
    # Health warnings remain prominent; normal Timer/guardian detail lives in settings.
    app.health_frame=tk.Frame(shell,background='#fff2d6',padx=6,pady=3)
    app.health_title=tk.Label(app.health_frame,background='#fff2d6',anchor='w',font=('Microsoft YaHei UI',9,'bold'));app.health_title.pack(fill='x')
    app.health_detail=tk.Label(app.health_frame,background='#fff2d6',anchor='w',justify='left',wraplength=510,font=('Microsoft YaHei UI',9));app.health_detail.pack(fill='x')
    detailbar=ttk.Frame(shell);detailbar.pack(fill='x',pady=(5,3))
    ttk.Label(detailbar,text='记录与工具').pack(side='left')
    def history():
        from question_history_view import show_history
        show_history(app)
    for text,command in [('历史',history),('转写/耗时',app.show_transcripts),('恢复',app.resume_remote)]:
        ttk.Button(detailbar,text=text,command=command).pack(side='right',padx=(4,0))
    notebook=ttk.Notebook(shell);notebook.pack(fill='both',expand=True)
    logtab=ttk.Frame(notebook,padding=4);ratings=ttk.Frame(notebook,padding=4)
    preview=ttk.Frame(notebook);tools=ttk.Frame(notebook,padding=5)
    for frame,text in [(logtab,'运行记录'),(ratings,'评分详情'),(preview,'识别画面'),(tools,'设置')]:notebook.add(frame,text=text)
    app.v2_log=ScrolledText(logtab,height=5,wrap='word',font=('Microsoft YaHei UI',9),state='disabled');app.v2_log.pack(fill='both',expand=True)
    app.rating_table=ttk.Treeview(ratings,columns=('dimension','result'),show='headings',height=3)
    app.conversation_table=ttk.Treeview(ratings,columns=('dimension','result'),show='headings',height=3)
    for table in (app.rating_table,app.conversation_table):
        table.heading('dimension',text='评分项');table.heading('result',text='判断')
        table.column('dimension',width=115,stretch=False);table.column('result',width=350)
    for key,title in [('quality','音质'),('speaker','音色相似度'),('pronunciation','发音忠实度'),('naturalness','自然度'),('overall','整体偏好')]:app.rating_table.insert('','end',iid=key,values=(title,'待分析'))
    for key,title in CONVERSATION_ROWS:app.conversation_table.insert('','end',iid=key,values=(title,'待分析'))
    app.conversation_clues=ScrolledText(ratings,height=3,wrap='word',font=('Microsoft YaHei UI',9),state='disabled')
    app.conversation_clues.pack(side='bottom',fill='both',expand=True)
    app.canvas=tk.Canvas(preview,background='#202b40',height=100,highlightthickness=0);app.canvas.pack(fill='both',expand=True)
    ttk.Label(preview,textvariable=app.summary,wraplength=510).pack(fill='x')
    def change_timer_policy():
        future=getattr(app,'task_future',None)
        if app.local_work_pending() or future is not None and not future.done():
            app.test_mode_var.set(getattr(app,'run_test_mode',False))
            app.status.set('请结束本轮后再切换计时器保护。')
    ttk.Checkbutton(tools,text='暂停/故障时仅停助手，不操作网页 Timer',variable=app.test_mode_var,command=change_timer_policy).pack(anchor='w')
    ttk.Label(tools,textvariable=app.guard_status,wraplength=510).pack(fill='x',pady=3)
    from v2_phone_notify import configured as phone_configured
    ttk.Label(tools,text='手机故障通知：'+('已配置' if phone_configured() else '未配置')+' · 独立于网页 Timer').pack(anchor='w')
    ttk.Button(tools,text='旧计时监护设置',command=app.show_guard_settings).pack(anchor='w')
    ttk.Button(tools,text='手动换题后继续',command=app.manual_complete_and_continue).pack(anchor='w',pady=3)
    app.arena_panel=ttk.Frame(shell)
    def switch_task(*_):
        app.rating_table.pack_forget();app.conversation_table.pack_forget()
        if app.task_mode.get()==ARENA:
            card.pack_forget();notebook.pack_forget();app.arena_panel.pack(fill='both',expand=True,after=actions)
        else:
            app.arena_panel.pack_forget();card.pack(fill='x',after=actions);notebook.pack(fill='both',expand=True,after=detailbar)
            table=app.conversation_table if app.task_mode.get()==CONVERSATION else app.rating_table
            table.pack(side='top',fill='x',before=app.conversation_clues)
    app.task_mode.trace_add('write',switch_task);switch_task()
    def display_reason(*_):
        text=app.rationale_preview.get()
        app.v2_reason.set(text.replace('本题 rationale','理由',1))
    app.rationale_preview.trace_add('write',display_reason);display_reason()
    def display_status(*_):
        text=app.status.get();app.v2_status.set(short_status(text))
        app.v2_log.configure(state='normal');app.v2_log.insert('end',text+'\n')
        if int(app.v2_log.index('end-1c').split('.')[0])>120:app.v2_log.delete('1.0','20.0')
        app.v2_log.see('end');app.v2_log.configure(state='disabled')
    app.status.trace_add('write',display_status)
    def select_execution(event=None,*,initial=False):
        mode=app.v2_execution.get()
        if not configure_execution(app,mode,initial=initial):
            app.v2_execution.set(TEST if getattr(app,'conversation_test_before_submit',False) else PRODUCTION)
            app.status.set('任务仍在运行，请结束本轮后再切换正式/测试。');return
        app.v2_execution_hint.set('正式：回填 → Submit → 确认换题后继续' if mode==PRODUCTION else '测试：回填后停在提交前，不自动提交')
    app.v2_execution_combo.bind('<<ComboboxSelected>>',select_execution)
    # CLI flags are assigned after IntegratedApp.__init__; synchronize once afterward.
    root.after_idle(lambda:select_execution(initial=True))
    from v2_controls import install_dashboard_update
    install_dashboard_update(app)
    from v2_phone_notify import install as install_phone_notify
    install_phone_notify(app)
    app.status.set('选择远程窗口后开始。');app.refresh()
