"""V2-only error notifications. No window, player or Timer operations."""
import hashlib,json,threading,re
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CHANNEL=ROOT/'artifacts/v2_phone_notifications'

def configured():
    from phone_notify import settings
    config=settings(CHANNEL/'notification_settings.json')
    return bool(config.get('enabled') and config.get('token_dpapi') and config.get('chat_id'))

def queue_failure(app,payload,root=CHANNEL):
    from phone_notify import enqueue
    flow=getattr(app,'conversation_workflow',None)
    identity=dict(getattr(flow,'identity',()) or ())
    message=str(payload.get('message','未知错误'))
    stage=payload.get('stage')
    if not stage or stage=='run':stage=getattr(flow,'v2_stage',None) or getattr(app,'conversation_phase','未知')
    stage={'submit':'提交后确认换题','fill':'回填','locate_form':'定位表单',
           'analysis':'后台分析','dialogue_capture':'录音','startup':'启动','identify':'识别'}.get(stage,stage)
    evidence={'generation':getattr(app,'generation',0),'folder':str(getattr(flow,'folder','')),
              'identity':identity,'stage':stage,'message':message}
    key='v2_error_'+hashlib.sha256(json.dumps(evidence,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:32]
    cache=getattr(app,'v2_phone_queued',None)
    if cache is None:cache={};app.v2_phone_queued=cache
    cache_key=(str(root),key)
    if cache_key in cache:return key
    text=('答题助手 V2：出错停止\n阶段：'+str(stage)+'\n题号：'+
          str(identity.get('prompt','未知'))+' / '+str(identity.get('run','未知'))+
          '\n原因：'+message+'\n本通知不操作网页或 Timer；提交是否成功须以网站实际状态为准。')
    result=enqueue(text,key=key,root=root)
    cache[cache_key]=True
    if len(cache)>128:cache.pop(next(iter(cache)))
    return result

def install(app):
    """Observe the existing displayed error; network work stays off UI thread."""
    import compact_ui
    from phone_notify import delivery_worker
    if getattr(app,'v2_phone_installed',False):return
    app.v2_phone_installed=True
    original=compact_ui.show_task_error
    def show(target,payload):
        original(target,payload)
        if target is app:
            variable=getattr(app,'rationale_preview',None)
            if variable is not None and callable(getattr(variable,'get',None)):
                preview=variable.get()
                if isinstance(preview,str) and '等待模型生成' in preview:
                    variable.set('流程已停止，当前不在生成理由；请查看上方具体原因。')
            try:queue_failure(app,payload)
            except (OSError,ValueError,TypeError) as exc:
                app.v2_phone_enqueue_error=type(exc).__name__
    compact_ui.show_task_error=show
    stop=getattr(app,'stop',None)
    if callable(stop):
        def observed_stop(reason=None,**kwargs):
            # Manual stop/pause/close is not a fault. Observe only explicit
            # failure reasons; the notification never requests a Timer stop.
            if (reason and not re.search('用户|人工|测试结束|接管',reason)
                    and re.search('失联|失败|异常|故障|无响应|超时',reason)):
                try:queue_failure(app,{'message':reason})
                except (OSError,ValueError,TypeError):pass
            return stop(reason=reason,**kwargs)
        app.stop=observed_stop
    closed=threading.Event()
    app.v2_phone_closed=closed
    app.v2_phone_thread=threading.Thread(target=delivery_worker,args=(CHANNEL,closed),daemon=True)
    app.v2_phone_thread.start()
    app.root.bind('<Destroy>',lambda event:closed.set() if event.widget is app.root else None,add='+')
