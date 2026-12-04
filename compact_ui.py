"""Small, single-entry dashboard for the integrated assistant."""
import tkinter as tk
import time
from tkinter import ttk


def show_legacy_model_summary(app,data,folder):
    """Keep the compact summary in sync with the original audio workflow."""
    import json
    from pathlib import Path
    model=data.get('model') or {}
    reference=data.get('reference_delivery')
    if reference:
        label={'naturalness_five_level':'自然度五档','scene_fit_five_level':'场景语气适配'}.get(reference.get('variant'),'参考表达还原')
        if hasattr(app,'top_result'):app.top_result.set(label+'：'+reference.get('choice','需复核'))
        if hasattr(app,'rationale_preview'):
            app.rationale_preview.set('本题 rationale（'+label+'）：'+reference.get('rationale',''))
        return
    overall=(data.get('form_judgments') or model.get('judgments',{})).get('overall',{})
    choice=data.get('prepared_rationale',{}).get('winner') or overall.get('judgment','需复核')
    if hasattr(app,'top_result'):app.top_result.set('模型整体偏好：'+choice)
    if not hasattr(app,'rationale_preview'):return
    path=Path(folder)/'legacy_overall_rationale.json'
    try:saved=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):saved={}
    if saved.get('text'):
        state='已填写并核验' if saved.get('state')=='verified' else '待核验'
        app.rationale_preview.set('本题 rationale（'+state+'）：'+saved['text'])
    elif data.get('prepared_rationale',{}).get('text'):
        app.rationale_preview.set('本题 rationale（已准备）：'+data['prepared_rationale']['text'])
    else:
        app.rationale_preview.set('本题 rationale：模型结果已出，正在填写。')


def build_dashboard(app):
    root=app.root
    for widget in root.winfo_children():widget.destroy()
    root.title('向日葵助手 · 自动答题')
    root.geometry('680x690')
    root.minsize(560,460)
    root.configure(background='#f3f5f9')
    style=ttk.Style(root)
    style.theme_use('clam')
    style.configure('.',font=('Microsoft YaHei UI',10),background='#f3f5f9',foreground='#25324a')
    style.configure('Card.TFrame',background='#ffffff')
    style.configure('Card.TLabel',background='#ffffff')
    style.configure('Title.TLabel',font=('Microsoft YaHei UI',13,'bold'))
    style.configure('Muted.TLabel',foreground='#657187')
    style.configure('Primary.TButton',font=('Microsoft YaHei UI',12,'bold'),padding=(12,10),
                    background='#315fe8',foreground='#ffffff',borderwidth=0)
    style.map('Primary.TButton',background=[('disabled','#a8b5d6'),('active','#244ed0')])
    style.configure('Stop.TButton',padding=(8,8),foreground='#a52e3b',background='#fceef0')
    style.configure('TButton',padding=(10,6))
    style.configure('Treeview',rowheight=26,background='#ffffff',fieldbackground='#ffffff')
    style.configure('Treeview.Heading',font=('Microsoft YaHei UI',10,'bold'))
    app.top_result=tk.StringVar(value='本题尚未生成评价')
    viewport=tk.Canvas(root,background='#f3f5f9',highlightthickness=0)
    scrollbar=ttk.Scrollbar(root,orient='vertical',command=viewport.yview)
    scrollbar.pack(side='right',fill='y')
    viewport.pack(side='left',fill='both',expand=True)
    viewport.configure(yscrollcommand=scrollbar.set)
    shell=ttk.Frame(viewport,padding=16)
    content=viewport.create_window((0,0),window=shell,anchor='nw')
    shell.bind('<Configure>',lambda event:viewport.configure(scrollregion=viewport.bbox('all')))
    viewport.bind('<Configure>',lambda event:viewport.itemconfigure(content,width=event.width))
    header=ttk.Frame(shell);header.pack(fill='x',pady=(0,6))
    ttk.Label(header,text='自动答题助手',style='Title.TLabel').pack(side='left')
    app.run_indicator=tk.StringVar(value='待命')
    ttk.Label(header,textvariable=app.run_indicator,foreground='#315fe8').pack(side='right')
    target=ttk.Frame(shell);target.pack(fill='x')
    ttk.Label(target,text='远程窗口').pack(side='left',padx=(0,10))
    app.combo=ttk.Combobox(target,state='readonly',width=36)
    app.combo.pack(side='left',fill='x',expand=True)
    ttk.Button(target,text='刷新',command=app.refresh).pack(side='left',padx=(8,0))
    app.follow_tasking=tk.BooleanVar(value=False)
    from task_modes import ARENA, CONVERSATION, LEGACY, MODES
    mode_row=ttk.Frame(shell);mode_row.pack(fill='x',pady=(10,0))
    ttk.Label(mode_row,text='任务模式').pack(side='left',padx=(0,10))
    app.task_mode=tk.StringVar(value=CONVERSATION)
    app.mode_combo=ttk.Combobox(mode_row,textvariable=app.task_mode,values=MODES,state='readonly',width=38)
    app.mode_combo.pack(side='left',fill='x',expand=True)
    app.mode_help=tk.StringVar()
    def update_mode_help(*_):
        if app.task_mode.get()==ARENA:
            app.mode_help.set('A/B 交付物：开始后自动识别页面，可直接切换和试用作品。')
            return
        app.mode_help.set('原有音频评估：回填评分 → 按弹窗问题写简短理由 → 核对后自动确认；无需每题定位具体词语。' if app.task_mode.get()==LEGACY else
                          ('双人对话：完整录音 → 本机分析 → 下滚回填核对 → 自动单次 Submit。' if getattr(app,'conversation_auto_submit',False) else
                           '双人对话：完整录音 → 本机分析 → 下滚回填选项 → 等你核对并手动点 Submit。模型分析期间不反复点播。'))
    app.task_mode.trace_add('write',update_mode_help)
    update_mode_help()
    app.test_mode_var=tk.BooleanVar(value=False)
    def change_test_mode():
        if app.local_work_pending():
            app.test_mode_var.set(getattr(app,'run_test_mode',False))
            app.status.set('请先暂停并等待后台结束，再切换测试模式。')
    ttk.Checkbutton(shell,text='计时保护（暂停时不操作网页 Timer）',
                    variable=app.test_mode_var,command=change_test_mode).pack(anchor='w',pady=(6,0))
    actions=ttk.Frame(shell);actions.pack(fill='x',pady=(8,8))
    app.start_button=ttk.Button(actions,text='开始新一轮',style='Primary.TButton',command=app.confirmed_start)
    app.start_button.pack(side='left',fill='x',expand=True)
    app.pause_button=ttk.Button(actions,text='暂停',width=6,command=app.manual_takeover)
    app.pause_button.pack(side='left',padx=(8,0))
    app.continue_button=ttk.Button(actions,text='继续',width=6,command=app.continue_round)
    app.continue_button.pack(side='left',padx=(8,0))
    app.stop_button=ttk.Button(actions,text='结束 · Esc',style='Stop.TButton',command=app.stop)
    app.stop_button.pack(side='left',padx=(8,0))
    app.task_type=tk.StringVar(value='题型将自动识别')
    app.audio_status=tk.StringVar(value='等待开始')
    app.result_context=tk.StringVar(value='新一轮从当前网页识别，助手计数从 1 开始；继续旧题请使用“核对保存的题目并继续”。')
    app.human_status=tk.StringVar(value='选齐后等 3–5 秒自动 Submit；你可以修改，也可以提前提交。')
    app.model_duration=tk.StringVar(value='—')
    app.question_duration=tk.StringVar(value='—')
    app.question_stage=tk.StringVar(value='等待开始')
    app.rationale_preview=tk.StringVar(value='本题 rationale：等待识别题目。')
    app.activity_status=tk.StringVar(value='答题尚未运行')
    app.conversation_summary=tk.StringVar(value='')
    app.status.set('选中远程窗口后开始。')
    card=ttk.Frame(shell,style='Card.TFrame',padding=10);card.pack(fill='x')
    # Keep live progress above the long operating instructions, so the
    # current stage remains visible in the normal compact window.
    card.pack_configure(after=actions)
    app.health_frame=tk.Frame(shell,background='#fff2d6',padx=10,pady=8)
    app.health_title=tk.Label(app.health_frame,background='#fff2d6',foreground='#7a4300',
        font=('Microsoft YaHei UI',11,'bold'),anchor='w')
    app.health_title.pack(fill='x')
    app.health_detail=tk.Label(app.health_frame,background='#fff2d6',foreground='#7a4300',
        wraplength=580,justify='left',anchor='w',font=('Microsoft YaHei UI',10))
    app.health_detail.pack(fill='x',pady=(3,0))
    ttk.Label(card,textvariable=app.question_stage,style='Card.TLabel',
              font=('Microsoft YaHei UI',12,'bold'),foreground='#315fe8').pack(anchor='w')
    rationale_label=ttk.Label(card,textvariable=app.rationale_preview,style='Card.TLabel',wraplength=500,justify='left')
    rationale_label.pack(anchor='w',fill='x',pady=(5,4))
    rationale_label.bind('<Configure>',lambda event:rationale_label.configure(wraplength=max(200,event.width)))
    status=ttk.Label(card,textvariable=app.status,style='Card.TLabel',wraplength=500)
    status.pack(anchor='w',fill='x',pady=(4,10))
    status.bind('<Configure>',lambda event:status.configure(wraplength=max(200,event.width)))
    metrics=ttk.Frame(card,style='Card.TFrame');metrics.pack(fill='x')
    for title,var in [('模型',app.model_duration),('本题耗时',app.question_duration)]:
        column=ttk.Frame(metrics,style='Card.TFrame');column.pack(side='left',fill='x',expand=True)
        ttk.Label(column,text=title,style='Card.TLabel',foreground='#657187').pack(anchor='w')
        ttk.Label(column,textvariable=var,style='Card.TLabel',font=('Microsoft YaHei UI',11,'bold')).pack(anchor='w',pady=(2,0))
    details=ttk.Frame(shell)
    details.pack(fill='both',expand=True,pady=(8,0))
    detail_header=ttk.Frame(details);detail_header.pack(fill='x',pady=(0,4))
    ttk.Label(detail_header,text='评价详情与工具',style='Title.TLabel').pack(side='left')
    def open_history():
        from question_history_view import show_history
        show_history(app)
    ttk.Button(detail_header,text='历史',command=open_history).pack(side='right')
    ttk.Button(detail_header,text='转写与耗时',command=app.show_transcripts).pack(side='right',padx=(0,4))
    ttk.Button(detail_header,text='恢复保存题目',command=app.resume_remote).pack(side='right',padx=(0,4))
    notebook=ttk.Notebook(details);notebook.pack(fill='both',expand=True)
    result=ttk.Frame(notebook,padding=10);tools=ttk.Frame(notebook,padding=10);preview=ttk.Frame(notebook)
    notebook.add(result,text='评价结果');notebook.add(tools,text='设置与历史');notebook.add(preview,text='识别画面')
    ttk.Label(result,textvariable=app.task_type).pack(anchor='w')
    app.top_result_label=ttk.Label(result,textvariable=app.top_result,wraplength=780)
    app.top_result_label.pack(fill='x')
    def wrap_online_comment(event):
        if getattr(app,'conversation_direct_audio_review',False):
            app.top_result_label.configure(wraplength=max(220,event.width-24))
    result.bind('<Configure>',wrap_online_comment,add='+')
    ttk.Label(result,textvariable=app.audio_status,wraplength=780).pack(fill='x',pady=6)
    app.rating_table=ttk.Treeview(result,columns=('dimension','result'),show='headings',height=5)
    app.rating_table.heading('dimension',text='维度');app.rating_table.heading('result',text='评价与依据')
    app.rating_table.column('dimension',width=110,stretch=False);app.rating_table.column('result',width=600)
    app.rating_table.pack(fill='both',expand=True)
    for key,title in [('quality','音质'),('speaker','音色相似度'),('pronunciation','发音忠实度'),('naturalness','自然度'),('overall','整体偏好')]:
        app.rating_table.insert('','end',iid=key,values=(title,'等待本题分析'))
    app.conversation_table=ttk.Treeview(result,columns=('dimension','result'),show='headings',height=5)
    app.conversation_table.heading('dimension',text='评分项');app.conversation_table.heading('result',text='助手判断')
    app.conversation_table.column('dimension',width=130,stretch=False);app.conversation_table.column('result',width=550)
    for key,title in CONVERSATION_ROWS:
        app.conversation_table.insert('','end',iid=key,values=(title,'等待本机自动听评'))
    result_context_label=ttk.Label(result,textvariable=app.result_context,wraplength=780)
    result_context_label.pack(fill='x',pady=6)
    from tkinter.scrolledtext import ScrolledText
    app.conversation_clues=ScrolledText(result,wrap='word',height=10,font=('Microsoft YaHei UI',10))
    app.conversation_clues.pack(fill='both',expand=True,pady=4)
    app.conversation_clues.insert('1.0','分析完成后，这里显示每项含义、建议与 A/B 片段线索。')
    app.conversation_clues.configure(state='disabled')
    def show_clues():
        report=getattr(app,'conversation_clue_report','')
        window=tk.Toplevel(app.root);window.title('本题逐项判断与线索');window.geometry('850x650')
        from tkinter.scrolledtext import ScrolledText
        view=ScrolledText(window,wrap='word',font=('Microsoft YaHei UI',11));view.pack(fill='both',expand=True)
        try:
            from conversation_clues import from_report
            content=from_report(report) if report else '本题录音分析尚未完成，完成后将在这里显示逐项线索。'
        except (OSError,ValueError,KeyError,TypeError) as exc:content='本题报告暂不可读：'+str(exc)
        view.insert('1.0',content);view.configure(state='disabled')
    ttk.Button(result,text='逐项判断与线索（含 A/B 片段位置）',command=show_clues).pack(fill='x',pady=4)
    def change_result_mode(*_):
        conversation=app.task_mode.get()==CONVERSATION
        app.rating_table.pack_forget();app.conversation_table.pack_forget()
        if app.task_mode.get()==ARENA:
            app.human_status.set('点「开始评审」自动读取当前页面。')
            app.task_type.set('A/B 交付物评审')
            return
        table=app.conversation_table if conversation else app.rating_table
        table.pack(fill='both',expand=True,before=result_context_label)
        app.human_status.set(('按本题实际评分项核验并自动单次 Submit；明确冲突或缺少依据时保留现场。' if getattr(app,'conversation_auto_submit',False) else
            '按本题实际评分项给出推荐并回填；提交前验收时保留网页供核对。') if conversation else '选齐后等 3–5 秒自动 Submit；你可以修改，也可以提前提交。')
        app.task_type.set('双人对话 · 按当前表单评分' if conversation else '题型将自动识别')
    app.task_mode.trace_add('write',change_result_mode)
    change_result_mode()
    ttk.Button(tools,text='我已手动换题，继续本轮',command=app.manual_complete_and_continue).pack(anchor='w',pady=3)
    ttk.Checkbutton(tools,text='自动跟随网页开工 / 停工（高级）',variable=app.follow_tasking,command=app.toggle_tasking_follow).pack(anchor='w',pady=3)
    ttk.Button(tools,text='准备自动跟随',command=app.prepare_tasking_follow).pack(anchor='w',pady=3)
    ttk.Label(tools,textvariable=app.human_status,wraplength=780).pack(fill='x',pady=6)
    ttk.Label(tools,textvariable=app.mode_help,wraplength=780).pack(fill='x')
    ttk.Label(tools,textvariable=app.activity_status,wraplength=780).pack(fill='x')
    ttk.Label(tools,text='日常使用无需调整。设置从下一次开始生效。').pack(anchor='w',pady=(0,8))
    ttk.Button(tools,text='故障通知与远程停计时',command=app.show_guard_settings).pack(anchor='w',pady=3)
    ttk.Label(tools,textvariable=app.guard_status,style='Muted.TLabel',wraplength=620).pack(fill='x')
    setting=ttk.Frame(tools);setting.pack(fill='x',pady=10)
    for index,(title,var) in enumerate([('补听停顿最少秒',app.pause_min),('最多秒',app.pause_max),('最多滚动段数',app.scroll_max)]):
        ttk.Label(setting,text=title).grid(row=index,column=0,sticky='w',pady=3)
        ttk.Entry(setting,textvariable=var,width=8).grid(row=index,column=1,padx=8)
    app.canvas=tk.Canvas(preview,background='#202b40',height=220,highlightthickness=0)
    app.canvas.pack(fill='both',expand=True)
    ttk.Label(preview,textvariable=app.summary,wraplength=780).pack(fill='x',padx=8,pady=6)
    app.arena_panel=ttk.Frame(shell)
    def switch_workspace(*_):
        if app.task_mode.get()==ARENA:
            card.pack_forget()
            details.pack_forget()
            app.arena_panel.pack(fill='both',expand=True,after=actions)
            app.start_button.configure(text='开始评审')
        else:
            app.arena_panel.pack_forget()
            card.pack(fill='x',after=actions)
            details.pack(fill='both',expand=True,after=card,pady=(8,0))
    app.task_mode.trace_add('write',switch_workspace)
    switch_workspace()
    app.refresh()


CONVERSATION_ROWS=(('speaker','参考声音相似度'),('pronunciation','发音与清晰度'),('responsiveness','响应性'),('naturalness','对话自然度'),('overall','整体偏好'),('human_a','A 真人 / AI'),('human_b','B 真人 / AI'))


def show_conversation_phase(app,phase):
    if phase=='identify' and hasattr(app,'rationale_preview'):
        app.rationale_preview.set('本题 rationale：等待模型生成。')
    stages={'startup':'检查音频运行环境','startup_failed':'启动失败','identify':'识别题目','reference_capture':'录制参考音','dialogue_capture':'录制 A/B',
            'analysis':'本机分析','locate_form':'核对评分区','fill':'填写评分',
            'submit':'提交并确认结果','await_manual_submit':'等待人工确认','await_agent_submit':'在线听评确认后提交',
            'next_question_verifying':'接续下一题','next_question_confirmed':'已确认换题',
            'await_rationale_review':'补全本题理由（录音已保留）',
            'await_preference_review':'偏好或理由未通过核验，等待复核（录音已保留）'}
    if phase=='await_preference_review' and hasattr(app,'rationale_preview'):
        app.rationale_preview.set('本题偏好或理由尚未通过核验；请结合保留的录音复核选项与理由。')
    if (phase=='await_manual_submit' and (getattr(app,'conversation_direct_audio_review',False)
            or getattr(getattr(app,'conversation_workflow',None),'direct_audio_review',False))
            and getattr(app,'conversation_required_keys',None)==['overall']):
        stages[phase]='判断与填写'
    app.conversation_phase=phase
    if hasattr(app,'question_stage'):
        app.question_stage.set(f'连续第 {app.conversation_sequence} 题 · {stages[phase]}')
    if hasattr(app,'model_duration'):
        if phase=='identify':app.model_duration.set('未启动')
        elif phase=='analysis':app.model_duration.set('正在启动')
        elif phase=='locate_form':app.model_duration.set('分析完成')


def reset_conversation_result(app):
    app.conversation_clue_report=''
    if hasattr(app,'conversation_clues'):
        app.conversation_clues.configure(state='normal');app.conversation_clues.delete('1.0','end')
        app.conversation_clues.insert('1.0','本题正在分析，尚未生成片段线索。');app.conversation_clues.configure(state='disabled')
    app.conversation_required_keys=None
    for name,value in (('top_result','本题正在处理，尚未生成评价。'),
                       ('conversation_summary',''),('model_duration','—'),('rationale_preview','本题 rationale：等待模型生成。'),
                       ('question_duration','—'),('result_context','本题尚未生成听评报告。'),
                       ('human_status','本题正在听评。'),('audio_status','本题正在处理。')):
        variable=getattr(app,name,None)
        if variable is not None:variable.set(value)
    table=getattr(app,'conversation_table',None)
    if table is not None:
        for key,title in CONVERSATION_ROWS:table.item(key,values=(title,'待生成'))


def show_conversation_startup(app,payload):
    app.conversation_startup_state=payload
    if payload['state']=='checking':
        reset_conversation_result(app)
        # The previous legacy flow remains on disk. It must not supply this
        # conversation's counters, submit state or stopped-Timer message.
        app.audio_workflow=None;app.conversation_workflow=None
        app.conversation_sequence=payload.get('sequence',1)
        app.conversation_started=time.monotonic()
        show_conversation_phase(app,'startup')
        app.status.set('正在检查双人对话音频运行环境；尚未开始录音或点击。')
    elif payload['state']=='ready':
        app.status.set(payload['notice'])
        if payload.get('gpu_error') and getattr(app,'result_context',None) is not None:
            app.result_context.set('GPU 启动原因：'+payload['gpu_error'])
        if payload.get('device')=='cpu':
            for name in ('top_result','audio_status'):
                variable=getattr(app,name,None)
                if variable is not None:variable.set(payload['notice'])


def show_task_error(app,payload):
    app.task_failure=payload
    if payload.get('task_kind')=='conversation' and payload.get('stage')=='startup':
        app.conversation_startup_state={**getattr(app,'conversation_startup_state',{}),
                                        'state':'failed','error':payload}
        app.conversation_phase='startup_failed'
    title='启动失败' if payload.get('stage')=='startup' else '任务失败'
    message=title+'：'+payload['message']
    for name in ('status','audio_status','top_result'):
        variable=getattr(app,name,None)
        if variable is not None:variable.set(message)
    for name,value in (('model_duration',title),('question_stage',title)):
        variable=getattr(app,name,None)
        if variable is not None:variable.set(value)


def show_conversation_result(app,payload):
    if payload.get('report'):app.conversation_clue_report=payload['report']
    if payload.get('report') and hasattr(app,'conversation_clues'):
        try:
            from conversation_clues import from_report
            content=from_report(payload['report'])
        except (OSError,ValueError,KeyError,TypeError) as exc:content='本题线索暂不可读：'+str(exc)
        app.conversation_clues.configure(state='normal');app.conversation_clues.delete('1.0','end')
        app.conversation_clues.insert('1.0',content);app.conversation_clues.configure(state='disabled')
    if not hasattr(app,'conversation_table'):return
    if 'rationale_preview' in payload and hasattr(app,'rationale_preview'):
        app.rationale_preview.set(payload['rationale_preview'])
    judgments=payload.get('judgments',{})
    if 'required_keys' in payload:app.conversation_required_keys=payload['required_keys']
    if payload.get('variant')=='reference_inputs_pending_form':
        for key,title in CONVERSATION_ROWS:
            app.conversation_table.item(key,values=(title,'待核对本题评分表'))
        app.result_context.set('参考音及 A/B 采集中，尚未完成题型核对。')
        app.human_status.set('采集完成后核对全部评分项及理由要求。')
        return
    if payload.get('variant')=='reference_persona' or set(judgments)=={'speaker'}:
        if hasattr(app,'rationale_preview'):app.rationale_preview.set('本题无需填写 rationale。')
        choice=judgments.get('speaker',{}).get('judgment','Unknown')
        summary=('参考声音题：正在完整采集两段参考音与 A/B。' if payload.get('phase')=='capturing'
                 else 'Persona Likeness：'+((payload.get('unresolved_message') or '尚无一致结论，待现场判断') if choice=='Unknown' else choice))
        if choice in ('A','B') and payload.get('tentative'):summary+='（倾向推断）'
        for key,title in CONVERSATION_ROWS:
            app.conversation_table.item(key,values=(title,'本题不适用'))
        app.result_context.set('参考声音听评报告：'+payload.get('report',''))
        for name in ('conversation_summary','top_result','human_status'):
            variable=getattr(app,name,None)
            if variable is not None:variable.set(summary)
        if payload.get('manual_submit_required'):
            message=payload.get('unresolved_message') or '参考声音对比尚无一致结论，尚未自动选 A/B；录音已保留，等待现场判断。'
            app.human_status.set(message);app.status.set(message)
        return
    required=payload.get('required_keys')
    for key,title in CONVERSATION_ROWS:
        if required and key not in required:
            app.conversation_table.item(key,values=(title,'本题不要求'))
            continue
        choice=judgments.get(key,{}).get('judgment','Unknown')
        raw_choice=choice
        source_candidate=(key.startswith('human_') and judgments.get(key,{}).get('source')=='pella_with_local_speech_activity_guard')
        if source_candidate:title=key[-1].upper()+' 录音来源（非自然度）'
        choice={'Both Good':'两者都好','Both Bad':'两者都差','Unknown':
                '在线听评待补全' if getattr(app,'conversation_agent_assisted_submit',False) else '待你确认／补选'}.get(choice,choice)
        if source_candidate and raw_choice!='Unknown':choice+='（候选，未验证）'
        if judgments.get(key,{}).get('uncertainty')=='low_confidence_estimate':choice+='（估计）'
        app.conversation_table.item(key,values=(title,choice))
    app.result_context.set('本机听评报告：'+payload.get('report',''))
    if hasattr(app,'conversation_summary'):
        labels={'Both Good':'都好','Both Bad':'都差','Unknown':'待复核'}
        prefix=('本题听评：' if any(item.get('source') in ('online_agent_review','explicit_user_review') for item in judgments.values()) else '模型候选：')
        summary=prefix+'；'.join(title+' '+labels.get(
            judgments.get(key,{}).get('judgment','Unknown'),judgments.get(key,{}).get('judgment','Unknown'))
            for key,title in CONVERSATION_ROWS if not required or key in required)
        estimates=sum(item.get('uncertainty')=='low_confidence_estimate' for item in judgments.values())
        if estimates:summary+='；'+str(estimates)+' 项为低置信度估计'
        app.conversation_summary.set(summary)
        if hasattr(app,'top_result'):app.top_result.set(summary+'。网页回填进度见当前阶段。')
    if payload.get('model_seconds') is not None:
        app.model_duration.set(f"{payload['model_seconds']:.1f} 秒")
    pending=sum(judgments.get(key,{}).get('judgment','Unknown')=='Unknown' for key in (required or judgments))
    app.human_status.set(f'评价已生成；{pending} 项待复核。网页选项是否已填，以当前阶段提示为准。')
    if payload.get('manual_submit_required'):
        if getattr(app,'conversation_agent_assisted_submit',False):
            message=('本题文字已读回，正在自动核对评分与单次提交授权。' if payload.get('rationale_verified')
                     else '在线听评补齐本题后，自动填全、核验并单次提交。')
        elif (payload.get('required_keys')==['overall'] and (getattr(app,'conversation_direct_audio_review',False)
                or getattr(getattr(app,'conversation_workflow',None),'direct_audio_review',False))):
            message=('本题理由已填写并读回，保留当前结果。' if payload.get('rationale_verified')
                     else '本题选择已保留，理由尚待补全。' if 'overall' in payload.get('answers_present',[])
                     else '音频笔记已保存，当前选择尚未可靠判定。')
        elif payload.get('required_keys')==['overall'] and 'overall' not in payload.get('answers_present',[]):
            message='本题总体偏好尚未可靠判定；录音和分析已保留，待复核，尚未填写或提交。'
        else:
            message='推荐已准备好：请检查并补齐选项，然后由你点击网页上的 Submit ratings。助手会等待，不会自动提交。'
        app.human_status.set(message)
        app.status.set(message)
        app.root.bell()


def show_health_alert(app,alert):
    signature=(alert['level'],alert['title'],alert['detail'],alert['action']) if alert else (None,)
    if signature==getattr(app,'health_render_signature',None):return
    app.health_render_signature=signature
    if not alert:
        app.health_frame.pack_forget();return
    color,ink=('#fde9ec','#9a2033') if alert['level']=='error' else ('#fff2d6','#7a4300')
    app.health_frame.configure(background=color)
    app.health_title.configure(background=color,foreground=ink,text=alert['title'])
    app.health_detail.configure(background=color,foreground=ink,text=alert['detail']+'\n'+alert['action'])
    if not app.health_frame.winfo_manager():
        app.health_frame.pack(fill='x',pady=(8,0))
