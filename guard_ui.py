"""Local Telegram pairing and status; never display stored bot credentials."""
from pathlib import Path
import secrets
import threading
import queue
import tkinter as tk
from tkinter import ttk
from uuid import uuid4

from audio_lab.durable_io import write_json
from phone_notify import settings,crypt_token,telegram_api,paired_chat,save_settings,enqueue


def show_settings(app):
    from fault_guard import ROOT,ensure_guard,read
    window=tk.Toplevel(app.root);window.title('故障通知与远程停计时');window.geometry('760x650')
    body=ttk.Frame(window,padding=20);body.pack(fill='both',expand=True)
    ttk.Label(body,text='停止时立即告警，同时核对远程 Stop Timer',font=('Microsoft YaHei UI',13,'bold')).pack(anchor='w')
    ttk.Label(body,text='人工停止、恢复耗尽或长时间无进展会停止远程计时。\n远程断连时会如实报告“未确认停止”；断网通知保存在本机，恢复后重试。',wraplength=700).pack(anchor='w',pady=10)
    config=settings();token=tk.StringVar();chat=tk.StringVar(value=config.get('chat_id',''))
    code=secrets.token_hex(3);message=tk.StringVar(value='已保存机器人令牌；留空表示保留。' if config.get('enabled') else '尚未配置手机通知。')
    ttk.Label(body,text='1. 在 Telegram 打开官方 @BotFather，发送 /newbot，按提示创建机器人。').pack(anchor='w',pady=(10,3))
    ttk.Label(body,text='2. 将 BotFather 给出的机器人令牌粘贴到这里（不发送到 Codex 聊天）：').pack(anchor='w')
    ttk.Entry(body,textvariable=token,show='•',width=75).pack(fill='x',pady=6)
    ttk.Label(body,text='3. 打开你刚创建的机器人，在私聊发送下面这条消息：').pack(anchor='w')
    pair=ttk.Entry(body,width=35);pair.insert(0,'/start '+code);pair.configure(state='readonly');pair.pack(anchor='w',pady=6)
    ttk.Label(body,text='4. 点击“读取配对”，然后保存并发送测试通知。').pack(anchor='w')
    def actual_token():
        value=token.get().strip()
        if value:return value
        if config.get('token_dpapi'):return crypt_token(config['token_dpapi'],decrypt=True)
        raise ValueError('请先在上方粘贴机器人令牌')
    def background(action):
        try:value=actual_token()
        except Exception as exc:message.set(str(exc));return
        message.set('正在请求 Telegram，请稍候…')
        def work():
            try:results.put((True,action(value)))
            except Exception as exc:
                # Avoid rendering raw network exceptions containing a token URL.
                text=str(exc) if isinstance(exc,ValueError) else '请求失败，请检查令牌、机器人私聊和网络。'
                results.put((False,text))
        threading.Thread(target=work,daemon=True).start()
    results=queue.Queue()
    def poll_results():
        if not window.winfo_exists():return
        try:
            while True:
                success,value=results.get_nowait()
                if success=='guard':message.set(value);continue
                if success:done(value)
                else:message.set(value)
        except queue.Empty:pass
        window.after(100,poll_results)
    window.after(100,poll_results)
    def done(value):chat.set(value);message.set('配对成功，收件人已确认。请保存并发送测试通知。')
    ttk.Button(body,text='读取配对',command=lambda:background(lambda value:paired_chat(telegram_api(value,'getUpdates',{'timeout':0,'allowed_updates':['message']}),code))).pack(anchor='w',pady=8)
    ttk.Label(body,textvariable=chat).pack(anchor='w')
    def save():
        try:
            save_settings(actual_token(),chat.get())
            config.clear();config.update(settings());token.set('')
            key=enqueue('自动答题助手：Telegram 测试通知。故障时会报告原因、阶段及远程计时是否已确认停止。')
            ensure_guard();message.set('配置已保存，测试通知已排队。请在手机确认收到；本机回执将自动更新。')
            app.guard_test_notification=key
        except Exception as exc:message.set(str(exc) if isinstance(exc,ValueError) else '保存失败，请检查本机设置。')
    ttk.Button(body,text='保存并发送测试通知',command=save).pack(anchor='w',pady=8)
    def check_timer():
        try:
            if not app.guard_ready():message.set(app.status.get());return
            future=getattr(app,'task_future',None)
            if future is not None and not future.done():
                message.set('请先停止或人工接管，等待答题后台退出后再单独核对 Timer。');return
            hwnd=app.select_window();identity=uuid4().hex
            # An explicit new check is a new operation, never a delayed old stop.
            app.guard_run_id=identity
            write_json(ROOT/'artifacts'/'timer_check_request.json',{'id':identity,'hwnd':hwnd,
                'run_id':identity})
            ensure_guard();message.set('正在核对远程计时。若 Stop Timer 仍在，会停止它；不会开始或恢复计时。')
        except Exception:message.set('请先选择实际的远程 KVM 窗口。')
    ttk.Button(body,text='核对并停止远程计时（不会开始任务）',command=check_timer).pack(anchor='w',pady=8)
    def update_guard():
        if getattr(app,'guard_update_in_progress',False):return
        app.guard_update_in_progress=True
        message.set('正在核对空闲监护身份并更新；不会操作网页。')
        def work():
            from fault_guard import restart_idle_guard
            try:result=restart_idle_guard()
            except Exception as exc:result=str(exc)
            finally:app.guard_update_in_progress=False
            results.put(('guard',result))
        threading.Thread(target=work,daemon=True).start()
    ttk.Button(body,text='更新空闲监护（不会操作网页）',command=update_guard).pack(anchor='w',pady=4)
    ttk.Label(body,textvariable=message,wraplength=700,foreground='#315fe8').pack(fill='x',pady=10)
    ttk.Label(body,textvariable=app.guard_status,wraplength=700).pack(fill='x')

