"""Read-only history and type snapshots; never loads an old live workflow."""
import json,os,threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
from question_archive import build,save_question_snapshot

ROOT=Path(__file__).resolve().parent


def describe(question,policy):
    marker=question['identity'];lines=[question['type_name'],
        f"Prompt {marker.get('prompt','未识别')} / Run {marker.get('run','未识别')}",
        f"保存 {question['attempt_count']} 次尝试；旧尝试保留，不复用为新题答案。",'']
    if question['type_id']==policy.get('id'):
        lines+=['题型快照：'+policy['name'],'识别规则：'+policy['recognition']['rule'],'当前配置的模型分工：']
        lines += [f"• {r['model']}：{r['role']}；触发：{r['trigger']}" for r in policy['model_roles']]
        lines+=['注意：以上为登记配置；下方另列每次实际档案证据。','固定流程：']
        lines += [f'{i+1}. {step}' for i,step in enumerate(policy['workflow'])]
        lines+=['快照 SHA256：'+policy.get('snapshot_sha256',''),'']
    for row in question['attempts']:
        lines += ['— '+row['attempt']+' —',f"状态：{row['state']}；选择：{row['choice'] or '未形成'}",
                  '理由：'+(row['rationale'] or '未形成'),
                  '本次读回：'+('已核验' if row['readback_verified_in_this_attempt'] else '未记录本次读回/仅保留旧证据'),
                  '档案记录的模型：'+('；'.join(row['actual_model_evidence']) or '记录未写全，查看原始文件'),
                  '目录：'+row['folder']]
        if row['failure']:lines.append('失败信息：'+str(row['failure'].get('error',row['failure'])))
        if row['direction_validation']:lines.append('选择/理由方向核验：'+json.dumps(row['direction_validation'],ensure_ascii=False))
        lines+=['录音 SHA256：'+json.dumps(row['audio_sha256'],ensure_ascii=False),'']
    return '\n'.join(lines)


def show_history(app,root=ROOT):
    existing=getattr(app,'question_history_window',None)
    if existing is not None and existing.winfo_exists():existing.lift();return existing
    win=tk.Toplevel(app.root);app.question_history_window=win
    win.title('题目历史 · 题型快照与模型');win.geometry('1120x760');win.minsize(720,500)
    ttk.Label(win,text='历史只读查看，不替换当前题目。按 Prompt＋Run 汇总，保留所有尝试。').pack(anchor='w',padx=12,pady=8)
    controls=ttk.Frame(win);controls.pack(fill='x',padx=12)
    filter_text=tk.StringVar();ttk.Label(controls,text='筛选题号 / 题型').pack(side='left')
    ttk.Entry(controls,textvariable=filter_text,width=38).pack(side='left',padx=8)
    status=tk.StringVar(value='正在读取本地元数据，不加载模型或录音……')
    ttk.Label(win,textvariable=status).pack(anchor='w',padx=12,pady=6)
    tree=ttk.Treeview(win,columns=('id','type','state','choice','tries'),show='headings',height=9)
    for key,label,width in [('id','Prompt / Run',190),('type','题型',240),('state','最近状态',190),('choice','选择',65),('tries','尝试',60)]:
        tree.heading(key,text=label);tree.column(key,width=width,stretch=True)
    tree.pack(fill='both',expand=True,padx=12)
    detail=ScrolledText(win,wrap='word',height=16,font=('Microsoft YaHei UI',10));detail.pack(fill='both',expand=True,padx=12,pady=8)
    data={'questions':[],'policy':{},'selected':None}
    def selected(_=None):
        selection=tree.selection()
        if not selection:return
        row=next((q for q in data['questions'] if q['key']==selection[0]),None)
        if row is None:return
        saved=save_question_snapshot(root,row)
        data['selected']=row;detail.configure(state='normal');detail.delete('1.0','end')
        detail.insert('1.0','本题快照：'+str(saved)+'\n\n'+describe(row,data['policy']));detail.configure(state='disabled')
    def render(*_):
        text=filter_text.get().strip().casefold();tree.delete(*tree.get_children())
        for row in data['questions']:
            marker=row['identity'];ident=f"{marker.get('prompt','未识别')} / {marker.get('run','—')}"
            if text and text not in (ident+' '+row['type_name']).casefold():continue
            latest=row['latest'];tree.insert('', 'end',iid=row['key'],values=(ident,row['type_name'],latest['state'],latest['choice'] or '—',row['attempt_count']))
        children=tree.get_children()
        if children:tree.selection_set(children[0]);selected()
    def load():
        status.set('正在读取本地元数据，不加载模型或录音……')
        def work():
            try:result=build(root,persist=True);error=None
            except Exception as exc:result=None;error=str(exc)
            def ready():
                if not win.winfo_exists():return
                if error:status.set('读取失败：'+error);return
                data['questions']=result['questions'];data['policy']=(result['type_snapshots'] or [{}])[0]
                status.set(f"已保存 {len(data['questions'])} 道题的历史索引；最新题不会清除旧题。")
                render()
            try:win.after(0,ready)
            except RuntimeError:pass
        threading.Thread(target=work,daemon=True).start()
    def open_archive():
        if data['selected']:os.startfile(data['selected']['latest']['folder'])
    ttk.Button(controls,text='刷新历史',command=load).pack(side='left',padx=6)
    ttk.Button(controls,text='打开所选题目录',command=open_archive).pack(side='left',padx=6)
    if callable(getattr(app,'load_saved_result',None)):
        ttk.Button(controls,text='旧版评审载入…',command=app.load_saved_result).pack(side='right')
    tree.bind('<<TreeviewSelect>>',selected);filter_text.trace_add('write',render);load()
    return win


if __name__=='__main__':
    from types import SimpleNamespace
    root=tk.Tk();root.withdraw()
    window=show_history(SimpleNamespace(root=root))
    window.protocol('WM_DELETE_WINDOW',root.destroy)
    root.mainloop()
