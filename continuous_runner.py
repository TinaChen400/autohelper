"""Keep the integrated task alive across recoverable per-attempt failures."""
from task_tracking import TaskTracking
from remote_ratings import SubmissionIncomplete,ReviewPending,JustificationBlocked
from playback import PlaybackEvidenceError,CaptureRepairPending,CaptureRepairFailed
from workflow import PauseUnconfirmed
from fault_policy import MAX_RECOVERY_ATTEMPTS,REMOTE_UNAVAILABLE_SECONDS
import time
from recovery_policy import RecoveryBudget,category


def retry_delay(attempt):
    return min(8,2**min(attempt,3))


class ContinuousRunner:
    def __init__(self,event,send,factory,remote_ready,cancel_requested,max_questions=None):
        self.event=event;self.send=send;self.factory=factory
        self.remote_ready=remote_ready;self.cancel_requested=cancel_requested
        self.max_recovery_attempts=MAX_RECOVERY_ATTEMPTS
        if max_questions is not None and (not isinstance(max_questions,int) or max_questions<1):
            raise ValueError('Question limit must be positive')
        self.max_questions=max_questions
        self.completed_questions=0

    def cancelled(self):
        if self.cancel_requested():self.event.set()
        return self.event.is_set()

    def wait(self,seconds):
        # Poll Esc even when focus/context checks are currently unavailable.
        for _ in range(max(1,round(seconds*5))):
            from worker_watch import pulse
            pulse('recovery_wait')
            if self.cancelled() or self.event.wait(.2):return False
            flow=getattr(self,'waiting_flow',None)
            step=getattr(flow,'recovery_wait_step',None)
            if callable(step) and self.remote_ready():
                try:step()
                except Exception:
                    # Supplemental movement/listening never consumes or resets
                    # the real recovery budget. The owning loop rechecks state.
                    if self.cancelled():return False
        return True

    def retire(self,flow):
        monitor=getattr(flow,'submit_monitor',None)
        if monitor is not None:monitor.stopped.set()
        flow.stop_recovery_observers()
        flow.finished.set()

    def run(self,initial_flow=None,initial_sequence=1):
        flow=initial_flow;attempt=0;started=initial_flow is not None
        budget=RecoveryBudget(self.max_recovery_attempts)
        unavailable_since=None
        recent_justifications=()
        tracking=TaskTracking(initial_sequence)
        if initial_flow is not None and getattr(initial_flow,'task_tracking',None):
            saved=initial_flow.task_tracking
            tracking.task_id=saved['task_id'];tracking.sequence=saved.get('task_sequence',1)
            tracking.started_at=saved.get('question_started_at',tracking.started_at)
            tracking.started_monotonic=getattr(initial_flow,'task_started_monotonic',tracking.started_monotonic)
            tracking.attempt=saved.get('attempt_number',1)
            tracking.previous_session=initial_flow.directory.name
        while not self.cancelled():
            from worker_watch import pulse
            pulse('runner_iteration')
            self.waiting_flow=flow
            if not self.remote_ready():
                if unavailable_since is None:unavailable_since=time.monotonic()
                if time.monotonic()-unavailable_since>=REMOTE_UNAVAILABLE_SECONDS:
                    self.send('status','远程窗口连续60秒不可用，停止答题并立即告警；Timer 仍需网站确认。')
                    self.event.set();break
                self.send('status','等待远程画面恢复或返回所选窗口；任务保持运行，暂不操作。')
                if not self.wait(2):break
                continue
            unavailable_since=None
            try:
                if flow is None:
                    flow=self.factory();started=False
                    flow.recent_justifications=recent_justifications
                    self.waiting_flow=flow
                    tracking.attach(flow)
                flow.finished.clear()
                if flow.remote_submitted is True:
                    # Submission is a one-way boundary. Never return to filling
                    # or click Submit again while its outcome is uncertain.
                    if attempt:flow.refresh_observation_context()
                    if not getattr(flow,'submission_observers_stopped',False):
                        flow.stop_recovery_observers()
                        stopper=getattr(flow,'stop_audio',None)
                        if callable(stopper):stopper()
                        flow.submission_observers_stopped=True
                    flow.wait_for_next_question()
                    recent_justifications=getattr(flow,'recent_justifications',())
                    self.completed_questions+=1
                    flow.log('batch_question_completed',completed=self.completed_questions,limit=self.max_questions)
                    self.retire(flow)
                    flow=None;attempt=0
                    if self.max_questions is not None and self.completed_questions>=self.max_questions:
                        self.send('status',f'本次已完成 {self.completed_questions} 题，达到设定上限，停止继续答题。')
                        self.event.set()
                        break
                    tracking=TaskTracking(tracking.sequence+1)
                    budget=RecoveryBudget(self.max_recovery_attempts)
                    continue
                if getattr(flow,'pending_review',False) is True:
                    if not flow.resume_pending_review():
                        if not self.wait(1):break
                        continue
                if getattr(flow,'capture_repair_pending',False) is True:
                    if not flow.recover_failed_capture():
                        self.retire(flow);flow=None;attempt=0
                        tracking=TaskTracking(tracking.sequence+1)
                        budget=RecoveryBudget(self.max_recovery_attempts)
                        continue
                    flow.capture_repair_pending=False
                    started=True
                if not started:
                    started=True
                    flow.run()
                elif flow.round_captured:
                    if not flow.recover_current_question():
                        self.retire(flow);flow=None;attempt=0
                        tracking=TaskTracking(tracking.sequence+1)
                        budget=RecoveryBudget(self.max_recovery_attempts)
                        continue
                else:
                    resume=getattr(flow,'resume_incomplete_question',None)
                    if callable(resume):
                        if not resume():
                            self.retire(flow);flow=None;attempt=0
                            tracking=TaskTracking(tracking.sequence+1)
                            budget=RecoveryBudget(self.max_recovery_attempts)
                            continue
                    else:
                        flow.stop_recovery_observers()
                        flow.stop_audio()
                        self.retire(flow);flow=None
                        continue
                if self.cancelled():break
                if flow.remote_submitted is True:
                    flow.save_completion_timing()
                    attempt=0
                    continue
                raise RuntimeError(getattr(flow,'remote_status',None) or '本题尚未完成，重新核对识别和评价。')
            except Exception as exc:
                if self.cancelled():break
                if isinstance(exc,JustificationBlocked):
                    flow.pending_review=True;flow.remote_status=str(exc)
                    flow.log('review_pending',reason=str(exc),recording_preserved=True)
                    self.send('status',str(exc));self.event.set();break
                if flow is not None and flow.remote_submitted is True and not isinstance(exc,SubmissionIncomplete):
                    # Any old playback/rating exception after a possible click
                    # belongs to outcome verification, never capture repair.
                    if not budget.consume('submission'):
                        self.send('status','提交结果经两次恢复仍未确认，保留提交边界并停止；不重复提交。')
                        self.event.set();break
                    self.send('status','已记录 Submit，继续核对提交结果和下一题。')
                    flow.refresh_observation_context()
                    if not self.wait(1):break
                    continue
                if isinstance(exc,CaptureRepairFailed):
                    flow.log('capture_repair_pending',reason=str(exc),recording_preserved=True)
                    self.send('status',str(exc))
                    self.event.set()
                    break
                if isinstance(exc,CaptureRepairPending):
                    self.send('status',str(exc))
                    if not self.wait(8):break
                    continue
                if ((isinstance(exc,(PlaybackEvidenceError,PauseUnconfirmed)) and not getattr(flow,'round_captured',False)) or getattr(flow,'capture_validation_failure',None)) and callable(getattr(flow,'recover_failed_capture',None)):
                    flow.capture_repair_pending=True
                    flow.log('capture_repair_pending',reason=getattr(flow,'capture_validation_failure',None) or str(exc),
                             recovery_error=str(exc),recording_preserved=True)
                    self.send('status','首轮录音校验失败，保留当前录音排查；不会重置次数反复重录整题。')
                    continue
                if isinstance(exc,ReviewPending) and flow is not None:
                    flow.pending_review=True
                    self.send('status',str(exc))
                    flow.log('review_pending',reason=str(exc),recording_preserved=True)
                    continue
                if isinstance(exc,SubmissionIncomplete) and flow is not None:
                    flow.remote_submitted=False
                    flow.submission_repair_pending=True
                    flow.submission_observers_stopped=False
                    progress=getattr(flow,'question_progress',None)
                    if progress is not None:progress.incomplete(exc.missing)
                    flow.log('submission_incomplete',missing=exc.missing)
                    flow.comparison_record.update(submission_observation={
                        **flow.comparison_record.data.get('submission_observation',{}),
                        'server_success_verified':False,'result':'incomplete_form','missing':exc.missing})
                    self.send('status','原题未提交成功，正在补选漏项并重新核对。')
                    attempt=0
                    continue
                from workflow import PlaybackClickBlocked
                if isinstance(exc,PlaybackClickBlocked):
                    message=str(exc)+'；结束本次答题，不再重复整轮定位和点击尝试。'
                    if flow is not None:
                        flow.remote_status=message
                        flow.log('playback_click_blocked',reason=str(exc),mouse_down_sent=False)
                    self.send('status',message);self.event.set();break
                attempt+=1
                component=category(exc)
                component_name={'ocr':'OCR 重建','model':'模型阶段恢复','page':'页面重新核对'}[component]
                limit=getattr(flow,'max_recovery_attempts',self.max_recovery_attempts)
                if not isinstance(limit,int) or limit<0:limit=self.max_recovery_attempts
                budget.limit=limit
                if not budget.consume(component):
                    message=f'自动恢复 {limit} 次仍未解决：{exc}；停止答题并交由监护停止远程计时。'
                    if flow is not None:
                        flow.remote_status=message
                        flow.log('recovery_exhausted',attempts=limit,reason=str(exc))
                    self.send('status',message)
                    self.event.set()
                    break
                recover=getattr(flow,'prepare_component_recovery',None)
                if callable(recover):recover(component)
                delay=retry_delay(attempt)
                if flow is not None:
                    flow.finished.clear()
                    flow.remote_status=f'自动恢复第 {attempt} 次（{component_name}）：{exc}；{delay} 秒后重新核对。'
                    try:
                        flow.log('continuous_recovery',attempt=attempt,reason=str(exc),retry_seconds=delay,
                                 submitted=flow.remote_submitted is True)
                    except OSError:pass
                self.send('status',f'自动恢复第 {attempt} 次（{component_name}）：{exc}；{delay} 秒后重试，无需重新开始。')
                if not self.wait(delay):break
        if flow is not None:
            if self.event.is_set():
                folder=getattr(flow,'audio_folder',None)
                if folder is not None:(folder/'STOP_ANALYSIS').touch()
                stopper=getattr(flow,'stop_audio',None)
                if callable(stopper):stopper()
            self.retire(flow)
