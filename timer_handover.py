"""One durable winner per run, shared by the UI and timer guardian.

Exclusive file creation is the decision: no read-then-write cancellation race.
An incomplete claim is treated as busy, never as permission to continue.
"""
import hashlib
import json
import os
import time
from pathlib import Path

from audio_lab.durable_io import write_json
from fault_policy import TIMER_PROCESS_SECONDS,TIMER_CLAIM_SECONDS


def paths(root,run_id):
    if not run_id:raise ValueError('接管缺少运行标识')
    folder=Path(root)/'artifacts'/'timer_handover'
    folder.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(run_id.encode('utf-8')).hexdigest()
    return folder/(key+'.claim'),folder/(key+'.json')


def claim(root,run_id,owner):
    path,_=paths(root,run_id)
    try:fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError:return False
    created=None
    if os.name=='nt':
        from fault_guard import ProcessRef
        process=ProcessRef(os.getpid())
        try:created=process.created
        finally:process.close()
    with os.fdopen(fd,'w',encoding='ascii') as output:
        output.write(json.dumps({'owner':owner,'pid':os.getpid(),'process_created':created,
            'started_epoch':time.time(),'deadline_epoch':time.time()+TIMER_CLAIM_SECONDS}));output.flush();os.fsync(output.fileno())
    return True


def state(root,run_id):
    path,result=paths(root,run_id)
    try:raw=path.read_text(encoding='ascii')
    except FileNotFoundError:return {'state':'unclaimed'}
    except OSError:return {'state':'failed','confirmed':False,'reason':'交接记录暂不可读，计时结果未知'}
    try:metadata=json.loads(raw);owner=metadata['owner']
    except (ValueError,KeyError,TypeError):metadata={};owner=raw
    if owner=='manual':return {'state':'manual','confirmed':False}
    try:
        saved=json.loads(result.read_text(encoding='utf-8'))
        if saved.get('state') in ('confirmed','failed') and isinstance(saved.get('confirmed'),bool):return saved
    except (OSError,ValueError,AttributeError):pass
    deadline=metadata.get('deadline_epoch',path.stat().st_mtime+TIMER_CLAIM_SECONDS)
    gone=False
    if os.name=='nt' and metadata.get('pid') and metadata.get('process_created'):
        from fault_guard import ProcessRef
        process=ProcessRef(metadata['pid'])
        try:gone=process.state(metadata['process_created'])=='gone'
        finally:process.close()
    if gone or time.time()>=deadline:
        return {'state':'failed','confirmed':False,'interrupted':True,
            'reason':'停计时处理进程已退出或超过等待期限；结果未知，不重复点击'}
    return {'state':'stopping' if owner=='stopping' else 'busy','confirmed':False,
            'started_epoch':metadata.get('started_epoch',path.stat().st_mtime),'deadline_epoch':deadline}


def request_takeover(root,run_id):
    claim(root,run_id,'manual')
    return state(root,run_id)


def combined_state(root,runs):
    results=[state(root,run) for run in runs]
    for status in ('busy','stopping','failed','confirmed'):
        for result in results:
            if result['state']==status:return result
    if results and all(result['state']=='manual' for result in results):return {'state':'manual','confirmed':False}
    return {'state':'busy','confirmed':False,'reason':'交接尚未确认'}


def begin_stop(root,run_id):
    return claim(root,run_id,'stopping')


def finish_stop(root,run_id,result):
    _,path=paths(root,run_id)
    if state(root,run_id)['state']=='manual':raise RuntimeError('人工已接管，禁止写入停止结果')
    write_json(path,{**result,'state':'confirmed' if result.get('confirmed') else 'failed'})


def recover_interrupted(root,run_id):
    result=state(root,run_id)
    if result.get('interrupted'):
        finish_stop(root,run_id,result)
        status_path=Path(root)/'artifacts/timer_stop_status.json'
        try:current=json.loads(status_path.read_text(encoding='utf-8'))
        except (OSError,ValueError):current={}
        if current.get('run_id')==run_id:
            write_json(status_path,{**current,**result})
    return result


def takeover_message(result):
    status=result['state']
    if status=='manual':
        return '已人工接管：尚未开始停 Timer，旧停止请求已取消。助手已请求停止鼠标操作；Timer 状态请以网页为准。'
    if status=='confirmed':
        return 'Timer 已确认停止。请在 Outlier 点 Continue Tasking；若显示 Start Timer 则点它恢复，通常无需刷新。恢复计时后再继续答题。'
    if status=='failed':
        return '停止结果未确认，请立即查看 Outlier。仍有 Stop Timer 表示可能还在计时；有 Continue Tasking / Start Timer 时点它恢复。不要仅凭刷新判断已恢复。'
    if status=='pending':
        return '已请求停止答题，尚未开始远程停 Timer；等待后台退出最多约8秒，随后单独显示远程操作和确认结果。'
    elapsed=max(0,int(time.time()-result.get('started_epoch',time.time())))
    return f'已经开始停 Timer，不能再取消。已等待{elapsed}秒；远程等待上限{TIMER_PROCESS_SECONDS}秒，超时结束进程另需最多约6秒。结果未知时请勿继续答题；完成后显示恢复方式。'
