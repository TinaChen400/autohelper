"""V2 pause/retained-resume controls; no implicit new question or playback."""
from pathlib import Path

def worker_busy(app):
    future=getattr(app,'task_future',None)
    return bool(future is not None and not future.done()) or app.local_work_pending()

def retained_question(app):
    flow=getattr(app,'conversation_workflow',None)
    # Button availability is cheap; the click and worker do full validation.
    for folder in (getattr(flow,'folder',None),getattr(app,'conversation_resume_folder',None),
                   getattr(app,'conversation_capture_resume_folder',None),getattr(flow,'resume_source',None),
                   getattr(flow,'capture_resume_source',None)):
        if isinstance(folder,(str,Path)):
            folder=Path(folder)
            if (folder/'conversation_review.json').exists() or any((folder/(n+'_playback.json')).exists() for n in ('A','B')):return True
    return False

def pause(app):
    from task_modes import CONVERSATION
    if app.task_mode.get()!=CONVERSATION:return app.manual_takeover()
    # Fence input before durable guardian/takeover I/O. The shared mouse checks
    # this event before every automatic input and inside observation waits.
    app.cancel.set()
    flow=getattr(app,'conversation_workflow',None)
    event=getattr(flow,'event',None)
    if event is not None:event.set()
    app.v2_pause_requested=True
    app.status.set('正在暂停自动操作，等待后台退出；网页音频可能继续播放。')
    result=app.manual_takeover()
    from v2_handbook import record
    record('operator_pause_requested',folder=getattr(flow,'folder',None),
           identity=getattr(flow,'identity',()),automatic_resume=False,web_player_pause_claimed=False)
    app.status.set('正在暂停，等待后台退出后可点“接着做”。' if worker_busy(app)
                   else '自动操作已暂停；点“接着做”恢复保存的本题。网页音频可能仍在播放。')
    return result

def resume(app):
    from task_modes import CONVERSATION
    if app.task_mode.get()!=CONVERSATION:return app.continue_round()
    if worker_busy(app):
        app.status.set('后台正在退出，尚未恢复；请等“接着做”可用。');return
    if not retained_question(app):
        app.status.set('尚无可恢复的本题资料，请点“开始”。');return
    from types import SimpleNamespace
    from v2_recovery_source import retain
    flow=getattr(app,'conversation_workflow',None)
    context=SimpleNamespace(folder=getattr(flow,'folder',None),identity=getattr(flow,'identity',()),
       resume_source=getattr(app,'conversation_resume_folder',None) or getattr(flow,'resume_source',None),
       capture_resume_source=getattr(app,'conversation_capture_resume_folder',None) or getattr(flow,'capture_resume_source',None))
    if retain(app,context) is not None:
        # Use the existing route without continue_round overwriting the
        # validated source with a newer empty/partial attempt folder again.
        from task_modes import route_selected_mode
        return route_selected_mode(app)
    # Existing continue_round binds the retained question and checks its actual
    # current ID before reuse; changed pages cannot receive the old answer.
    app.continue_round()

def sync(app):
    from task_modes import CONVERSATION
    if app.task_mode.get()!=CONVERSATION:
        app.v2_subtype.set('子题型：当前入口未登记')
        app.pause_button.configure(state='normal')
        return
    busy=worker_busy(app)
    if busy and not app.cancel.is_set():app.v2_pause_requested=False
    app.pause_button.configure(state='normal' if busy and not app.cancel.is_set() else 'disabled')
    app.continue_button.configure(text='接着做',state='normal' if not busy and retained_question(app) else 'disabled')
    if getattr(app,'v2_pause_requested',False):app.run_indicator.set('正在暂停' if busy else '已暂停')
    if app.start_button.cget('text')=='开始新一轮':app.start_button.configure(text='开始')
    flow=getattr(app,'conversation_workflow',None)
    subtype=getattr(flow,'v2_task_subtype',None)
    if isinstance(subtype,dict) and subtype.get('actual_form_verified'):
        app.v2_subtype.set(f"子题型 {subtype['number']} · {subtype['name']}")
    else:app.v2_subtype.set('子题型：待核验')

def install_dashboard_update(app):
    original=app.update_dashboard
    def update():
        original()
        sync(app)
    app.update_dashboard=update
