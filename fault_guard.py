"""Separate watchdog: stop this assistant before touching the remote timer."""
import ctypes as C
from ctypes import wintypes as W
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
import hashlib
from uuid import uuid4

from audio_lab.durable_io import write_json
from fault_policy import HEARTBEAT_SECONDS, REPEATED_FAULT_LIMIT,MODEL_PROCESS_SECONDS

ROOT=Path(__file__).resolve().parent
GUARD_PROTOCOL=3
# Keep the 0.1 s detection loop, but publish routine durable snapshots at 1 Hz.
# This stays below the existing 3 s readiness and 15 s lost-monitor limits.
GUARD_SNAPSHOT_SECONDS=1.0
PROSODY_BUILD_FILES=('agent_review_display.py','conversation_task_profile.py','audio_lab/paired_delivery_review.py','audio_lab/prosody_comment_cues.py',
    'audio_lab/emotion_features.py','audio_lab/delivery_features.py',
    'audio_lab/direct_delivery_notes.py','audio_lab/gemma_audio_probe.py','audio_lab/anyaudio_delivery_probe.py')
# Captured at import: an old process cannot advertise newly edited source code.
BUILD_FILES=('fault_guard.py','timer_handover.py','remote_timer.py','fault_policy.py','worker_watch.py','recovery_policy.py','stop_requests.py','timer_sentinel.py','tasking_cycle.py','round_handover.py','isolated_ocr.py','screen_ocr.py','vision.py','playback.py','integrated_app.py','remote_ratings.py','rating_reader.py','human_mouse.py','same_rating_dialog.py','justification_content.py','localized_justification.py','audio_lab/localized_delivery.py','audio_lab/observed_segments.py','audio_lab/naturalness_trial.py','audio_lab/pipeline.py','audio_lab/model_runtime.py','audio_lab/torch_asr.py','audio_lab/evaluate_clips.py')

BUILD_FILES+=('audio_lab/segment_session.py','audio_lab/single_player_repair.py')
BUILD_FILES+=('player_pixel_cache.py','player_clock_templates.py','player_visual_profiles.py',
              'player_layout_tracking.py','player_timeline_state.py','conversation_form_prefetch.py','conversation_form_tracking.py','conversation_rationale.py')
BUILD_FILES+=('assets/native_player_controls.json',)
BUILD_FILES+=('assets/reference_persona_header_v1.png','assets/reference_persona_header_v1.json')
BUILD_FILES+=('audio_lab/conversation_phrase_review.py',)
BUILD_FILES+=('reference_delivery.py','audio_lab/reference_delivery_review.py','five_level_worker.py')
BUILD_FILES+=('conversation_startup.py','dynamic_app.py','audio_lab/runtime_health.py')
BUILD_FILES+=('model_process.py','phone_notify.py')
BUILD_FILES+=('audio_lab/audio_only_processor.py',)
BUILD_FILES+=('audio_lab/speaker_verification.py','audio_lab/speaker_identity_review.py','conversation_fast_start.py')
BUILD_FILES+=('audio_lab/overall_delivery_review.py',)
BUILD_FILES+=('audio_lab/conversation_passage_evidence.py','conversation_comment_writer.py')
BUILD_FILES+=('audio_lab/criterion_evidence.py',)
BUILD_FILES+=('audio_lab/label_free_conversation_review.py',)
BUILD_FILES+=('audio_lab/blind_conflict_review.py','audio_lab/grounded_refinement.py')
BUILD_FILES+=('task_modes.py','compact_ui.py','conversation_auto.py','conversation_form.py',
    'conversation_ocr.py','conversation_replay.py','conversation_listening.py',
    'audio_lab/conversation_pipeline.py','conversation_resume.py',
    'audio_lab/local_conversation_review.py','audio_lab/local_reasoner.py',
    'audio_lab/conversation_evidence.py','audio_lab/independent_conversation_assessment.py',
    'audio_lab/compact_conversation_context.py','conversation_reference.py',
    'audio_lab/reference_pipeline.py','audio_lab/reference_voice_evidence.py',
    'audio_lab/reference_role_review.py','audio_lab/reference_decision.py','focus_handoff.py')

def source_build(root=ROOT):
    return hashlib.sha256(b''.join((Path(root)/name).read_bytes() for name in BUILD_FILES+PROSODY_BUILD_FILES)).hexdigest()

BUILD_FILES+=('conversation_entry.py','player_control_crop.py','conversation_drag_rewind.py')
GUARD_BUILD=source_build()


def guard_compatibility(root=ROOT,now=None,process_ref=None):
    now=time.time() if now is None else now
    status=read(Path(root)/'artifacts/fault_guard/status.json')
    if status.get('protocol')!=GUARD_PROTOCOL or status.get('build')!=GUARD_BUILD:
        return False,'监护版本不一致或尚未就绪；请更新独立监护后再开始，单独重开助手不能替换旧监护。'
    if now-status.get('heartbeat_epoch',0)>3:
        return False,'监护心跳已过期，暂不能开始任务。'
    process=(process_ref or ProcessRef)(status.get('pid',0))
    try:alive=process.state(status.get('process_created'))=='alive'
    finally:process.close()
    return (True,'助手与监护版本一致，心跳正常。') if alive else (False,'监护进程身份无法确认，暂不能开始任务。')


def monitor_lost(status,now=None,process_ref=None):
    if not status.get('pid') or not status.get('process_created'):return False
    process=(process_ref or ProcessRef)(status['pid'])
    try:gone=process.state(status['process_created'])=='gone'
    finally:process.close()
    if gone:return True
    now=time.time() if now is None else now
    # The synchronous timer worker intentionally occupies the guardian loop.
    return status.get('state')!='handling' and now-status.get('heartbeat_epoch',now)>=HEARTBEAT_SECONDS


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


class ProcessRef:
    """Pinned process handle; PID reuse never authorizes terminating another app."""
    def __init__(self,pid):
        self.api=C.WinDLL('kernel32',use_last_error=True)
        self.api.OpenProcess.argtypes=[W.DWORD,W.BOOL,W.DWORD];self.api.OpenProcess.restype=W.HANDLE
        self.api.GetProcessTimes.argtypes=[W.HANDLE,*([C.POINTER(W.FILETIME)]*4)]
        self.api.GetExitCodeProcess.argtypes=[W.HANDLE,C.POINTER(W.DWORD)]
        self.api.TerminateProcess.argtypes=[W.HANDLE,W.UINT]
        self.api.CloseHandle.argtypes=[W.HANDLE]
        self.handle=self.api.OpenProcess(0x1000|0x0001,False,int(pid))
        self.error=C.get_last_error() if not self.handle else 0
        self.created=None
        if self.handle:
            values=[W.FILETIME() for _ in range(4)]
            if self.api.GetProcessTimes(self.handle,*[C.byref(value) for value in values]):
                self.created=str(values[0].dwHighDateTime<<32|values[0].dwLowDateTime)

    def alive(self):
        value=W.DWORD()
        return bool(self.handle and self.api.GetExitCodeProcess(self.handle,C.byref(value)) and value.value==259)

    def state(self,created):
        if not self.handle:return 'gone' if self.error in (87,1168) else 'unknown'
        if self.created is None:return 'unknown'
        if self.created!=created:return 'gone'
        value=W.DWORD()
        if not self.api.GetExitCodeProcess(self.handle,C.byref(value)):return 'unknown'
        return 'alive' if value.value==259 else 'gone'

    def terminate(self):
        return bool(self.handle and self.api.TerminateProcess(self.handle,1))

    def close(self):
        if self.handle:self.api.CloseHandle(self.handle);self.handle=None


def ensure_guard(root=ROOT):
    return subprocess.Popen([sys.executable,str(Path(root)/'fault_guard.py')],cwd=str(root),
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def restart_idle_guard(root=ROOT,process_ref=None,launch=None):
    """Explicit local maintenance, only with a pinned, idle published owner."""
    root=Path(root);status=read(root/'artifacts/fault_guard/status.json')
    watch=read(root/'artifacts/fault_guard/watch.json')
    runtime=read(root/'artifacts/assistant_runtime_status.json')
    request=read(root/'artifacts/timer_check_request.json')
    if (status.get('state')!='idle' or status.get('active') or watch.get('active')
            or watch.get('pending_incident') or runtime.get('running')
            or request.get('id') and request['id']!=watch.get('last_check')):
        raise RuntimeError('助手或监护仍在处理任务，不能更新；先结束当前后台操作。')
    if not status.get('pid') or not status.get('process_created'):
        raise RuntimeError('旧监护缺少进程身份信息，不能安全替换。请退出旧监护或重启电脑，再打开新版助手。')
    process=(process_ref or ProcessRef)(status['pid'])
    try:
        if process.state(status['process_created'])=='alive':
            if not process.terminate():raise RuntimeError('无法结束空闲旧监护。')
            deadline=time.monotonic()+2
            while process.state(status['process_created'])=='alive' and time.monotonic()<deadline:time.sleep(.05)
        if process.state(status['process_created'])!='gone':raise RuntimeError('旧监护尚未确认退出，不启动第二个监护。')
    finally:process.close()
    (launch or ensure_guard)(root)
    return '已更新空闲监护；请等待版本和心跳核对完成后再开始。'


def fault_reason(status,now,alive=True):
    """Thresholds concern lack of progress, not elapsed time across many questions."""
    if not alive:return '助手进程已退出或崩溃'
    if now-status.get('heartbeat_epoch',now)>=HEARTBEAT_SECONDS:return '助手超过15秒未更新心跳，界面可能无响应'
    if status.get('cancel_requested') or not status.get('running'):
        return status.get('stop_reason') or status.get('worker_status') or '助手已停止运行'
    from worker_watch import stalled
    if stalled(status.get('answer_worker'),status.get('run_id'),now):
        return '答题线程超过检查点期限，可能卡死；界面心跳不能代替答题线程进展'
    if (status.get('analysis_active') and status.get('analysis_started_epoch') is not None
            and now-status['analysis_started_epoch']>=MODEL_PROCESS_SECONDS+30):
        return '后台模型超过总体硬期限，可能卡死；保留录音并停止远程计时'
    if status.get('repeated_fault_count',0)>=REPEATED_FAULT_LIMIT:return '同一故障在两次自动恢复后仍未解决'
    # A live worker can still recover or wait for the operator. Elapsed time
    # alone is a yellow signal, never authorization to stop it or its timer.
    return None


def notification_text(incident):
    status=incident['assistant'];timer=incident.get('timer',{})
    context=status.get('progress') or {}
    return (('自动答题助手已停止' if incident.get('assistant_stopped') else '自动答题助手故障，尚未确认退出')+'\n原因：'+incident['reason']+
        '\n题目：'+str(status.get('question_sequence','未知'))+' · '+context.get('label','未知阶段')+
        '\n远程计时：'+('已确认停止' if timer.get('confirmed') else '未确认停止，请尽快查看 Outlier')+
        ('\n按钮操作：'+('已发送点击，尚未确认停止' if timer['clicked'] else '尚未点击成功')
         if not timer.get('confirmed') and 'clicked' in timer else '')+
        '\n说明：'+timer.get('reason','尚未取得远程确认')+
        '\n时间：'+incident['occurred_at']+'\n记录：'+str(status.get('session','')))


class Guardian:
    def __init__(self,root=ROOT,stop_timer=None,process_ref=ProcessRef,clock=time.time,sleep=time.sleep,*,monotonic=time.monotonic):
        self.root=Path(root);self.folder=self.root/'artifacts'/'fault_guard';self.folder.mkdir(parents=True,exist_ok=True)
        self.state=read(self.folder/'watch.json');self.stop_timer=stop_timer;self.process_ref=process_ref
        self.clock=clock;self.sleep=sleep
        self.monotonic=monotonic
        self.last_watch_write=None;self.last_status_write=None;self.last_status_key=None
        self.alarm=None
        process=ProcessRef(os.getpid())
        try:self.process_created=process.created
        finally:process.close()

    def publish_timer(self,incident,state):
        write_json(self.root/'artifacts'/'timer_stop_status.json',{
            'run_id':incident['assistant']['run_id'],'state':state,
            'confirmed':incident['timer'].get('confirmed',False),
            'reason':incident['timer'].get('reason','网页 Timer 尚未确认停止'),
            'updated_epoch':self.clock(),'incident_id':incident['id']})

    def save(self,*,periodic=False):
        now=self.monotonic()
        if periodic and self.last_watch_write is not None and now-self.last_watch_write<GUARD_SNAPSHOT_SECONDS:
            return
        write_json(self.folder/'watch.json',self.state)
        self.last_watch_write=now

    def publish_status(self,phase,active=None):
        now=self.monotonic()
        # Fast-changing heartbeats/worker progress are snapshots, not a reason
        # to fsync on every poll. Ownership/task/phase changes publish at once.
        key=(phase,tuple((active or {}).get(name) for name in
             ('run_id','pid','process_created','task_id','running','cancel_requested')),
             self.state.get('last_incident'))
        if (phase in ('idle','armed') and key==self.last_status_key
                and self.last_status_write is not None and now-self.last_status_write<GUARD_SNAPSHOT_SECONDS):
            return
        write_json(self.folder/'status.json',{'heartbeat_epoch':self.clock(),'state':phase,
            'active':active,'last_incident':self.state.get('last_incident'),
            'protocol':GUARD_PROTOCOL,'build':GUARD_BUILD,'pid':os.getpid(),'process_created':self.process_created})
        self.last_status_write=now;self.last_status_key=key

    def check_request(self,request):
        """Consume a durable intent only after answer mouse ownership is gone."""
        from timer_handover import begin_stop,finish_stop,state as handover_state
        runtime=read(self.root/'artifacts/assistant_runtime_status.json')
        if runtime.get('running'):
            process=self.process_ref(runtime['pid'])
            try:gone=process.state(runtime.get('process_created'))=='gone'
            finally:process.close()
            if not gone:return None
        run=request.get('run_id') or request['id']
        if begin_stop(self.root,run):
            incident={'id':request['id'],'assistant':{'run_id':run},'timer':{'confirmed':False,
                'reason':'独立停止请求正在执行，网页 Timer 尚未确认停止'}}
            self.publish_timer(incident,'stopping')
            self.notify('警告：答题已停止，正在核对网页 Timer；确认前仍可能计时。',
                        key='check_pending_'+request['id'],cancel_on_manual_run=run)
            if self.alarm:
                try:self.alarm()
                except Exception:pass
            from remote_timer import stop_remote_timer
            try:result=(self.stop_timer or stop_remote_timer)(request['hwnd'],self.folder/('check_'+request['id']))
            except Exception as exc:result={'confirmed':False,'reason':str(exc)[:200]}
            finish_stop(self.root,run,result)
            result=handover_state(self.root,run)
            self.notify('远程 Timer 已确认停止。' if result.get('confirmed') else '远程 Timer 未确认停止，请立即查看 Outlier。',
                        key='check_result_'+request['id'])
        else:
            result=handover_state(self.root,run)
            if result['state']=='failed':
                self.notify('远程 Timer 停止结果未知，请立即查看 Outlier；不会重复点击未知会话。',
                            key='check_result_'+request['id'])
        if result['state'] in ('busy','stopping'):return None
        phase='cancelled' if result['state']=='manual' else 'confirmed' if result.get('confirmed') else 'failed'
        write_json(self.root/'artifacts/timer_check_result.json',{'id':request['id'],**result})
        write_json(self.root/'artifacts/timer_stop_status.json',{'run_id':run,**result,'state':phase})
        return result

    def notify(self,text,key,**kwargs):
        from phone_notify import enqueue
        try:enqueue(text,key=key,root=self.root,**kwargs)
        except OSError:
            # Network/outbox failures must not abort a previously authorized stop.
            if self.alarm:
                try:self.alarm()
                except Exception:pass

    def tick(self,status):
        from timer_handover import state as handover_state
        now=self.clock();active=self.state.get('active')
        if self.state.get('pending_incident'):
            from phone_notify import enqueue
            interrupted=self.state.pop('pending_incident')
            interrupted_run=interrupted['assistant']['run_id']
            cancelled=handover_state(self.root,interrupted_run)['state']=='manual'
            previous=handover_state(self.root,interrupted_run)
            interrupted['timer']=previous if previous['state']=='confirmed' else {'confirmed':False,'cancelled':cancelled,'reason':
                '人工已接管；中断的旧停止请求不再执行' if cancelled else '监护进程上次停止流程中断；不重复点击未知计时会话'}
            if not cancelled:
                from timer_handover import begin_stop,finish_stop
                begin_stop(self.root,interrupted_run);finish_stop(self.root,interrupted_run,interrupted['timer'])
            self.publish_timer(interrupted,'cancelled' if cancelled else 'confirmed' if interrupted['timer'].get('confirmed') else 'failed')
            path=self.folder/interrupted['id']/'incident.json'
            write_json(path,interrupted);enqueue(notification_text(interrupted),key='fault_'+interrupted['id'],root=self.root)
            self.state['last_incident']=str(path);self.save()
        if active:
            if handover_state(self.root,active['run_id'])['state']=='manual':
                self.state.pop('active',None);self.save();return
            same=status.get('run_id')==active.get('run_id') and status.get('pid')==active.get('pid')
            if same:
                task=status.get('task_id')
                task_at=active.get('task_observed_epoch',now) if task==active.get('task_id') else now
                task_changed=task!=active.get('task_id')
                active={**status,'task_observed_epoch':task_at};self.state['active']=active
                self.save(periodic=not task_changed)
            process=self.process_ref(active['pid'])
            try:
                process_state=process.state(active.get('process_created'))
                reason=('无法核对助手进程身份' if process_state=='unknown' else
                        fault_reason(active,now,alive=process_state=='alive'))
            finally:process.close()
            if reason:self.handle(active,reason);return
        elif (not status.get('test_mode') and status.get('run_id') and status.get('running') and status['run_id'] not in self.state.get('handled',[])
              and handover_state(self.root,status['run_id'])['state']!='manual'):
            self.state['active']={**status,'task_observed_epoch':now};self.save()
        self.publish_status('armed' if self.state.get('active') else 'idle',self.state.get('active'))

    def handle(self,status,reason):
        from timer_handover import state as handover_state,begin_stop,finish_stop
        run=status['run_id'];stop_claimed=False
        if handover_state(self.root,run)['state']!='unclaimed':
            if (self.state.get('active') or {}).get('run_id')==run:self.state.pop('active',None)
            self.state['handled']=(self.state.get('handled',[])+[run])[-50:]
            self.save();self.publish_status('idle');return
        identity=uuid4().hex;folder=self.folder/identity;folder.mkdir()
        incident={'id':identity,'reason':reason,'occurred_at':datetime.now().astimezone().isoformat(),
                  'assistant':status,'timer':{'confirmed':False,'reason':'正在停止答题并核对网页 Timer；在网站确认前仍可能继续计时'}}
        # Persist and alert before any cleanup / OCR / remote input can block.
        self.publish_timer(incident,'pending')
        self.notify('警告：助手正在停止，网页 Timer 尚未确认停止，请立即查看 Outlier。\n原因：'+reason+
                '\n时间：'+incident['occurred_at'],key='fault_pending_'+identity,cancel_on_manual_run=run)
        if self.alarm:
            try:self.alarm()
            except Exception:pass
        self.state['pending_incident']=incident
        self.state['handled']=(self.state.get('handled',[])+[status['run_id']])[-50:]
        self.state.pop('active',None);self.save()
        self.publish_status('handling',status)
        write_json(self.root/'artifacts'/'guardian_stop_request.json',
                   {'run_id':status['run_id'],'reason':reason,'incident_id':identity})
        recording=status.get('recording','')
        # Only an actual session under this workspace may receive a stop marker.
        if recording:
            candidate=Path(recording).resolve();base=(self.root/'audio_lab'/'sessions').resolve()
            if candidate.parent==base and candidate.is_dir():
                for name in ('STOP','FOLLOW_STOP','STOP_ANALYSIS'):(candidate/name).touch()
        process=self.process_ref(status['pid'])
        assistant_stopped=False
        try:
            process_state=process.state(status.get('process_created'))
            if process_state=='gone':assistant_stopped=True
            elif process_state=='alive':
                deadline=self.clock()+8
                while self.clock()<deadline:
                    if handover_state(self.root,run)['state']=='manual':break
                    current=read(self.root/'artifacts'/'assistant_runtime_status.json')
                    if current.get('run_id')==status['run_id'] and not current.get('running'):
                        assistant_stopped=True;break
                    if process.state(status.get('process_created'))=='gone':assistant_stopped=True;break
                    self.sleep(.2)
                if not assistant_stopped:
                    # Claim before termination too: takeover must not race a kill.
                    stop_claimed=begin_stop(self.root,run)
                    if stop_claimed:
                        self.publish_timer(incident,'stopping')
                        process.terminate()
                        self.sleep(.3);assistant_stopped=process.state(status.get('process_created'))=='gone'
        finally:process.close()
        incident['assistant_stopped']=assistant_stopped
        self.state['pending_incident']=incident;self.save()
        if assistant_stopped and not stop_claimed:
            stop_claimed=begin_stop(self.root,run)
        cancelled=handover_state(self.root,run)['state']=='manual'
        if stop_claimed and assistant_stopped:
            self.publish_timer(incident,'stopping')
            try:
                from remote_timer import stop_remote_timer
                stopper=self.stop_timer or stop_remote_timer
                incident['timer']=stopper(status.get('target_hwnd'),folder)
            except Exception as exc:
                incident['timer']={'confirmed':False,'reason':'远程计时停止未确认：'+str(exc)[:200]}
        elif cancelled:
            incident['timer']={'confirmed':False,'cancelled':True,'reason':'人工接管先于停计时开始；旧停止请求已取消，未执行远程停止'}
        else:
            decision=handover_state(self.root,run)
            incident['timer']=decision if decision['state'] in ('confirmed','failed','stopping','busy') else {
                'confirmed':False,'reason':'答题线程尚未确认退出，避免并发控制鼠标'}
        if stop_claimed:finish_stop(self.root,run,incident['timer'])
        write_json(folder/'incident.json',incident)
        phase=('cancelled' if cancelled else 'confirmed' if incident['timer'].get('confirmed') else
               'stopping' if incident['timer'].get('state') in ('stopping','busy') else 'failed')
        self.publish_timer(incident,phase)
        self.notify('已人工接管，旧停 Timer 请求已取消；未执行远程停止。' if cancelled else notification_text(incident),key='fault_'+identity)
        self.state['last_incident']=str(folder/'incident.json')
        self.state.pop('pending_incident',None)
        self.state.pop('active',None);self.save()
        self.publish_status('idle')


def main():
    from runtime_diagnostics import install
    install('guardian')
    from single_instance import SingleInstance
    from phone_notify import delivery_worker,OUTBOX_WAKE,deliver_pending
    mutex=SingleInstance(ROOT/'fault_guard_instance')
    if not mutex.acquire():return
    guard=Guardian()
    from stop_requests import StopRequestQueue
    stop_queue=StopRequestQueue(ROOT)
    import winsound
    guard.alarm=lambda:winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
    closed=threading.Event()
    threading.Thread(target=delivery_worker,args=(ROOT,closed),daemon=True).start()
    try:
        while True:
            try:
                guard.tick(read(ROOT/'artifacts'/'assistant_runtime_status.json'))
                if not guard.state.get('active'):
                    from stop_requests import resolve
                    for path,request in stop_queue.pending():
                        result=guard.check_request(request)
                        if result is not None:resolve(path,result)
                        break
                    request=read(ROOT/'artifacts'/'timer_check_request.json')
                    if request and request.get('id')!=guard.state.get('last_check'):
                        result=guard.check_request(request)
                        if result is not None:
                            guard.state['last_check']=request['id'];guard.save()
            except Exception as exc:
                import traceback
                write_json(guard.folder/'guard_error.json',{'type':type(exc).__name__,'at':time.time(),
                    'traceback':traceback.format_exc()[-4000:]})
            time.sleep(.1)
    finally:
        closed.set();OUTBOX_WAKE.set();mutex.close()


def launch_rescue(root,run_id):
    return subprocess.Popen([sys.executable,str(Path(root)/'fault_guard.py'),'--rescue',run_id],cwd=str(root),
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def rescue(run_id,root=ROOT,process_ref=ProcessRef,stop_timer=None,clock=time.time,sleep=time.sleep):
    """Independent fallback; it shares the exact same per-run stop claim."""
    from single_instance import SingleInstance
    from stop_requests import pending,resolve
    from phone_notify import delivery_worker,OUTBOX_WAKE,deliver_pending
    mutex=SingleInstance(Path(root)/('timer_rescue_'+hashlib.sha256(run_id.encode()).hexdigest()))
    if not mutex.acquire():return
    closed=threading.Event()
    threading.Thread(target=delivery_worker,args=(Path(root),closed),daemon=True).start()
    try:
        guard=Guardian(root,stop_timer,process_ref,clock,sleep)
        request=next(((path,item) for path,item in pending(root) if item['run_id']==run_id),None)
        if request is None:return
        path,item=request
        status=read(Path(root)/'artifacts/assistant_runtime_status.json')
        if status.get('run_id')==run_id and status.get('running'):
            guard.handle(status,'主监护失联，答题后台未退出；由独立停止保障处理')
        result=guard.check_request(item)
        if result is not None:resolve(path,result)
    finally:
        # The main guardian may be dead. Leave a live sender behind, and make
        # one delivery attempt after timer processing rather than exiting with
        # only a daemon sender whose final result could be abandoned.
        try:ensure_guard(root)
        except OSError:pass
        try:deliver_pending(Path(root))
        except Exception:pass
        closed.set();OUTBOX_WAKE.set();mutex.close()


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--rescue':rescue(sys.argv[2])
    else:main()
