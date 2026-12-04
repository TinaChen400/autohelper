"""Optional integration entry point; frozen click implementation stays unchanged."""
from dataclasses import asdict
from datetime import datetime
import json
import queue
from pathlib import Path
import subprocess
import threading
import time
import os
from contextlib import contextmanager
from tkinter import ttk
from tkinter import filedialog
from types import SimpleNamespace
import tkinter as tk
import cv2
import numpy as np

from dynamic_app import DynamicApp, grab, foreground
from workflow import Workflow, Settings, PauseUnconfirmed
from playback import PlaybackEvidenceError
from audio_lab.resilient_tracker import ResilientTracker
from audio_lab.comparison_record import ComparisonRecord, DIMENSIONS
from audio_lab.durable_io import write_json
from fault_policy import MAX_RECOVERY_ATTEMPTS

ROOT=Path(__file__).resolve().parent
AUDIO=ROOT/'audio_lab'


def workflow_activity(running,flow,now=None):
    now=time.monotonic() if now is None else now
    if not running:return '答题鼠标操作已停止；停 Timer 的操作与确认单独显示。'
    mouse=getattr(flow,'mouse',None)
    clicked=getattr(mouse,'last_click_at',None)
    if isinstance(clicked,(float,int)):
        activity=f'最近一次实际点击：{max(0,int(now-clicked))} 秒前（是否生效另行核对）'
    else:activity='尚未发送点击，正在识别或等待已确认的目标'
    status=getattr(flow,'worker_status',None)
    return '答题线程运行中 · '+activity+('。当前：'+status if isinstance(status,str) else '')


def verify_manual_next_question(previous, first, second):
    from rating_reader import marker_changed, marker_matches
    if not all(dict(marker).get('prompt') for marker in (previous,first,second)):
        raise RuntimeError('人工处理后尚未读全新旧题号，保持停止，请显示当前题号后重试。')
    if not marker_matches(first,second) or not marker_changed(previous,second):
        raise RuntimeError('尚未连续确认已换到另一题，保持停止，不复用旧题答案。')


class RecordedWorkflow(Workflow):
    direct_result_fill=True
    detailed_rationale_required=True
    tracker_type=ResilientTracker
    auto_submit=True
    # User policy: submit after dispatch, without rereading the chosen answers.
    submit_without_rating_recheck=True
    # Complete the current rating form without a random trip back to audio.
    # The first recording and model evaluation already belong to this question.
    mid_rating_review_enabled=False
    history_reuse_enabled=False
    strict_rating_order=True
    repair_empty_required=True
    require_current_rating_scan=True
    strict_source_attribution=True
    bounded_review=True
    max_recovery_attempts=MAX_RECOVERY_ATTEMPTS

    def replay_rounds(self):
        # The complete first round is the model's evidence. Supplemental
        # listening uses the existing guarded short-preview path immediately.
        self.log('replay_plan',count=0,policy='direct_form_after_complete_first_round')

    def confirm_unlocked_players(self):
        # The completed capture already proves playback through every player.
        # Preserve the checked geometry; unlocking changes the heading pixels,
        # so adopt them only after current-page and idle-control verification.
        began=time.monotonic()
        image,readings=self.observe_players()
        if (set(readings)!=set(self.settings.player_order) or
                not all(r.state=='idle' and r.total is not None and r.current==r.total for r in readings.values())):
            self.log('unlock_recheck_fallback',reason='players_not_confirmed_complete')
            return super().confirm_unlocked_players()
        self.reference=image.copy()
        self.locked_start=False
        self.log('unlock_recheck_complete',seconds=round(time.monotonic()-began,3),method='verified_current_player_pixels')

    def opening_previews(self):
        """Use the guarded webpage controls only while this model is pending."""
        done=getattr(self,'analysis_done',None)
        if done is None or done.is_set():return
        if getattr(self,'capture_verified',False) is not True:
            self.log('short_listen_skipped',reason='current_capture_not_verified')
            return
        self.prefetch_rating_form()
        if done.is_set():return
        self.log('short_listen_source',source='webpage',local_audio=False)
        return super().opening_previews()

    def prefetch_rating_form(self):
        """Read the form while models run; reuse only identical current pixels."""
        from rating_reader import read_rating_screen
        if getattr(self,'rating_prefetch',None) is not None:
            ready=getattr(self,'rationale_form_ready',None)
            if ready is not None:ready.set()
            return
        self.rating_prefetch={}
        try:
            image=self.snapshot()
            screen=read_rating_screen(self.detector,image)
            if not screen.get('form_schema'):return
            if screen['form_schema'].get('rationale_required'):
                from legacy_rationale import prepare_field
                prepare_field(self,image,screen)
            top=max(0,min(row['label_box'][1] for row in screen['rows'])-80)
            bottom=min(image.shape[0],max(y+h for x,y,w,h in screen['submit_boxes'])+40)
            self.rating_prefetch={'image':image.copy(),'screen':screen,'top':top,'bottom':bottom,
                                  'marker':tuple(self.question_marker)}
            self.log('rating_form_prefetched',required_keys=screen['form_schema']['required_keys'])
        except (OSError,RuntimeError,ValueError) as exc:
            self.log('rating_form_prefetch_unavailable',reason=str(exc))
        finally:
            ready=getattr(self,'rationale_form_ready',None)
            if ready is not None:ready.set()

    def cached_rating_screen(self,image):
        saved=getattr(self,'rating_prefetch',{})
        if not saved or tuple(self.question_marker)!=saved['marker'] or image.shape!=saved['image'].shape:return None
        top,bottom=saved['top'],saved['bottom']
        if image[top:bottom].tobytes()!=saved['image'][top:bottom].tobytes():return None
        from rating_reader import refresh_selections,submit_enabled
        screen=saved['screen']
        self.log('rating_form_prefetch_hit')
        return {**screen,'rows':refresh_selections(image,screen['rows']),
                'submit_enabled':submit_enabled(image,screen['submit_boxes'])}

    def waiting_cursor_step(self,image):
        # Waiting must not inject decorative mouse movement. Keep the saved
        # question and focus untouched until a real playback/form action.
        return

    def recovery_wait_step(self,allow_preview=True):
        """Wait without supplemental playback or decorative mouse input."""
        return

    @contextmanager
    def recognition_wait(self):
        """OCR waits do not move the mouse or spawn a cursor worker."""
        yield

    def log(self,kind,**data):
        if kind=='capture_validation_passed':self.capture_verified=True
        elif kind in ('capture_validation_failed','capture_repair_pending'):self.capture_verified=False
        folder=getattr(self,'audio_folder',None)
        if folder:data.setdefault('recording_session',folder.name)
        super().log(kind,**data)
        progress=getattr(self,'question_progress',None)
        if progress is not None:progress.observe(kind,**data)
        if kind in ('continuous_recovery','capture_repair_pending','review_pending') and getattr(self,'last_image',None) is not None:
            cv2.imwrite(str(self.directory/f'{kind}_last_frame.png'),self.last_image)
        from health_monitor import EVENTS
        if kind in EVENTS:
            self.send('health_event',{'event':kind,'data':{**data,
                'task_id':getattr(self,'task_tracking',{}).get('task_id')},'at':time.monotonic()})

    def status(self,text):
        self.worker_status=text
        super().status(text)

    def response_identity(self):
        from audio_lab.task_context import waveform_profiles,response_identity_evidence,WAVEFORM_METHOD
        record=getattr(self,'comparison_record',None)
        stored=record.data.get('question_visual_signature',{}) if record else {}
        if not stored:
            stored=(getattr(self,'recovery_identity',None) or {}).get('waveforms',{})
        method=record.data.get('question_visual_signature_method') if record else WAVEFORM_METHOD
        if (not stored or method!=WAVEFORM_METHOD) and getattr(self,'audio_folder',None):
            # Older saved sessions have a complete original screenshot.
            original=cv2.imread(str(self.audio_folder/'page.png'))
            if original is not None:
                lines=getattr(self.detector,'last_task_lines',[])
                plain=getattr(self.detector,'last_input_plain_text',False)
                try:
                    targets,_,_=self.detector.detect(original)
                    if {'A','B'}<=targets.keys():
                        stored=waveform_profiles(original,targets,('A','B'))
                        self.comparison_record.update(question_visual_signature={k:v.tolist() for k,v in stored.items()},
                            question_visual_signature_method=WAVEFORM_METHOD)
                finally:
                    self.detector.last_task_lines=lines
                    self.detector.last_input_plain_text=plain
        if not stored:return 'unknown'
        return response_identity_evidence(self.last_image,self.targets,stored)

    def question_has_changed(self,expected,observed):
        return self.identity_relation(expected,observed)=='different'

    def identity_relation(self,expected,observed):
        from question_identity import relation
        before,after=dict(expected or ()),dict(observed or ())
        mismatch=any(before[key]!=after[key] for key in before.keys()&after.keys())
        evidence=self.response_identity() if mismatch else 'unknown'
        result=relation(before,after,evidence)
        # Re-read the retained first-round image, rather than treating the
        # first OCR transcription as immutable ground truth. Require the
        # same complete, freshly decoded header on both actual images.
        if mismatch and result!='same' and getattr(self,'audio_folder',None):
            saved=cv2.imread(str(self.audio_folder/'page.png'))
            reader=getattr(self.detector,'read_question_marker',None)
            if saved is not None and callable(reader):
                origin=dict(reader(saved,fresh=True))
                origin_confirmed=getattr(self.detector,'last_marker_consensus',False) is True
                current=dict(reader(self.last_image,fresh=True))
                if origin_confirmed and getattr(self.detector,'last_marker_consensus',False) is True and set(origin)=={'prompt','run'} and origin==current:
                    result='same'
                    self.log('question_identity_saved_frame_verified',original_header=origin,current_header=current,
                             previous_expected=before,previous_observed=after)
        if mismatch:self.log('question_identity_check',expected=before,observed=after,
                             response_evidence=evidence,result=result)
        return result

    def guard_rating_action(self):
        if getattr(self,'remote_submitted',False):
            from question_progress import SubmissionPending
            raise SubmissionPending('已记录 Submit，正在确认结果；暂停本题后续点击。')
        if (getattr(self,'rating_identity_dirty',False) or
                getattr(self,'rating_input_revision',None)!=self.mouse.interference_count):
            raise RuntimeError('人工操作后重新核对题目身份，保留已有评价，不重播首轮。')

    def ensure_rating_identity(self):
        from rating_reader import question_marker,marker_changed,marker_matches
        expected=self.comparison_record.data.get('verified_question_marker') or self.comparison_record.data.get('question_marker') or self.question_marker
        # A complete, unchanged audio view already has current player geometry.
        # Verify its header directly before paying for another full-page OCR.
        fast=False
        if getattr(self,'targets',None) and callable(getattr(self.detector,'read_question_marker',None)):
            image=self.snapshot()
            from vision import glyph_state
            visible=all(0<=target.button[0]<image.shape[1] and 0<=target.button[1]<image.shape[0]
                        and glyph_state(image,target.button) in ('idle','active','locked')
                        for target in self.targets.values())
            if visible:
                observed=self.detector.read_question_marker(image)
                fast=isinstance(observed,(tuple,list)) and self.identity_relation(expected,observed)=='same'
        for _ in range(5):
            if fast:break
            self.identify()
            observed=question_marker(getattr(self.detector,'last_task_lines',[]))
            if self.identity_relation(expected,observed)!='unknown':break
            self.mouse.scroll(self.last_image.shape,down=False,notches=2)
        if self.question_has_changed(expected,observed):
            self.remote_question_changed=True
            raise RuntimeError('当前题目已变化，旧模型结果不再用于网页选择。')
        if self.identity_relation(expected,observed)!='same':
            raise RuntimeError('题号尚未读清，保留评价并重新识别。')
        self.rating_input_revision=self.mouse.interference_count
        self.rating_identity_dirty=False
        self.question_marker=tuple(observed)
        self.comparison_record.update(verified_question_marker=observed)
        self.log('rating_question_verified',expected=expected,observed=observed,
                 verification='current_header_and_visible_controls' if fast else 'relocated_players')

    def verify_recovery_identity(self):
        from rating_reader import question_marker,marker_matches
        from workflow import LocationUnconfirmed
        from dataclasses import replace
        from vision import stable_target
        image=self.snapshot()
        self.check_page(image)
        targets,_,_=self.detector.detect(image)
        observed=dict(question_marker(getattr(self.detector,'last_task_lines',[])))
        expected=dict((getattr(self,'comparison_record',None).data.get('verified_question_marker',())
                       if getattr(self,'comparison_record',None) else ()) or
                      (getattr(self,'recovery_identity',None) or {}).get('marker',())
                      or getattr(self,'question_marker',()))
        if not expected or not observed:
            raise LocationUnconfirmed('正在重新读取题号，保留已生成评价。')
        if self.identity_relation(expected,observed)!='same':
            raise LocationUnconfirmed('已检测到不同题号，重新确认当前题目。')
        # A heading can be rediscovered as "Inputs" or the reference prompt
        # while its actual player stays at the same location. The verified
        # question marker and button geometry define this retry boundary.
        if any(name not in targets or any(abs(a-b)>5 for a,b in zip(old.button,targets[name].button))
               for name,old in self.targets.items()):
            raise LocationUnconfirmed('播放器位置正在重新定位，保留已生成评价。')
        self.targets=targets
        self.log('recovery_identity_verified',marker=list(observed.items()),basis='question_marker_and_page_geometry')

    def refresh_observation_context(self):
        from assistant import client
        from human_mouse import HumanMouse
        self.mouse.geometry=client(self.hwnd)
        self.mouse.expected=HumanMouse.position()

    def stop_recovery_observers(self):
        observer=getattr(self,'rating_observer',None)
        if observer:
            observer.stopped.set()
            self.rating_observer=None
            # Cancelled read-only results are discarded by the observer.

    def recover_saved_decisions(self):
        """Repair text-dependent decisions without rerunning audio models."""
        from audio_lab.decision_engine import build_decisions
        from audio_lab.comparison_record import model_judgments
        model=self.comparison_record.data.get('model') or {}
        pipeline=model.get('pipeline',{})
        # Failed inference must still use its normal model retry path.
        if any(stage!='decisions' for stage in pipeline.get('stage_errors',{})):return False
        try:
            decisions=build_decisions(self.audio_folder)
            review_path=self.audio_folder/'pronunciation_review.json'
            if decisions['judgments']['pronunciation']['judgment']=='需复核' and not review_path.exists():
                self.status('使用已保存 A/B 音频进行一次独立转写复核，不重播整题。')
                from audio_lab.pipeline import review_pronunciation_once
                review_pronunciation_once(self.audio_folder,str(AUDIO/'.venv'/'Scripts'/'python.exe'))
                decisions=build_decisions(self.audio_folder)
        except (OSError,ValueError,KeyError) as exc:
            self.log('saved_decisions_unavailable',reason=str(exc));return False
        pipeline={**pipeline,'state':'draft_ready','reason':'','stage_errors':{}}
        (self.audio_folder/'pipeline_status.json').write_text(json.dumps(pipeline,ensure_ascii=False,indent=2),encoding='utf-8')
        self.comparison_record.update(model={**model,'state':'draft_ready','reason':'',
            'judgments':model_judgments(self.audio_folder),'pipeline':pipeline})
        self.log('saved_decisions_recovered',audio_models_rerun=False)
        return True

    def resume_pending_review(self):
        observer=getattr(self,'rating_observer',None)
        if self.remote_question_changed or not observer or observer.stopped.is_set():
            self.pending_review=False;return True
        completion=self.comparison_record.data.get('rating_completion',{})
        if completion.get('all_required_observed') and completion.get('submit_enabled_observed'):
            self.pending_review=False;return True
        model=self.comparison_record.data.get('model') or {}
        if model.get('pipeline',{}).get('stage_errors'):
            self.pending_review=False;return True
        return False

    def recover_current_question(self):
        from workflow import LocationUnconfirmed
        from rating_reader import question_marker,marker_changed,marker_matches
        self.stop_recovery_observers()
        # Window/focus recovery uses fresh geometry. All controls are then
        # located again; no old screen coordinates survive the recovery.
        self.refresh_observation_context()
        if getattr(self,'submission_repair_pending',False) is True:
            from remote_ratings import same_layout,submission_missing_rows
            from rating_reader import refresh_selections
            image=self.snapshot()
            old=getattr(self,'submitted_screen',{}).get('rows',[])
            reader=getattr(self.detector,'read_question_marker',None)
            marker=reader(image) if reader else ()
            previous=dict(getattr(self,'question_marker',()))
            if isinstance(marker,(tuple,list)) and marker_changed(previous,marker):return False
            current=refresh_selections(image,old)
            if submission_missing_rows(old,current) and same_layout(self.submitted_image,image,old):
                self.submission_repair_pending=False
                self.inspect_ratings()
                return True
        thread=getattr(self,'analysis_thread',None)
        if thread and thread.is_alive():
            self.status('等待本题已有分析完成，不重复启动模型。')
            while thread.is_alive():
                self.recovery_wait_step()
                self.mouse.wait_observation(.2)
            self.stop_recovery_observers()
        previous=dict(self.comparison_record.data.get('verified_question_marker') or self.comparison_record.data.get('question_marker') or getattr(self,'question_marker',()))
        last_reason='尚未定位音频区，稍后继续识别。'
        for _ in range(8):
            image=self.snapshot()
            try:
                self.identify()
                marker=question_marker(getattr(self.detector,'last_task_lines',[]))
                self.log('recovery_question_marker',expected=previous,observed=dict(marker))
                if self.question_has_changed(previous,marker):
                    self.mouse.wait_observation(.5)
                    self.identify()
                    confirmation=question_marker(getattr(self.detector,'last_task_lines',[]))
                    if marker==confirmation and self.question_has_changed(previous,confirmation):
                        self.log('recovery_new_question',marker=marker)
                        progress=getattr(self,'question_progress',None)
                        if progress is not None:progress.page_changed(marker,submission_observed=False)
                        return False
                    raise RuntimeError('题目编号暂不稳定，等待重新识别。')
                if previous and self.identity_relation(previous,marker)!='same':
                    last_reason='播放器已定位，但题号尚未完整识别；保留录音和评价，继续核对题号。'
                    self.mouse.scroll(image.shape,down=False,notches=2)
                    continue
                self.verify_recovery_identity()
                break
            except LocationUnconfirmed as exc:
                last_reason=str(exc)
                self.mouse.scroll(image.shape,down=False,notches=3)
        else:raise RuntimeError(last_reason)
        if getattr(self,'five_level_task',None):
            from reference_delivery import load_result
            model=self.comparison_record.data.get('model') or {}
            try:
                load_result(self.audio_folder)
                if model.get('state')!='draft_ready':raise ValueError('需重新分析')
            except (OSError,ValueError):
                self.analysis_done.clear()
                self.analysis_thread=threading.Thread(target=self.finish_audio_and_analyze,daemon=True)
                self.analysis_thread.start()
                while not self.analysis_done.is_set():self.mouse.wait_observation(.2)
            self.inspect_ratings()
            return True
        model=self.comparison_record.data.get('model') or {}
        if (model.get('state') not in ('draft_ready','partial_ready') or
                any(stage!='decisions' for stage in model.get('pipeline',{}).get('stage_errors',{})) or any(
                item.get('judgment')=='需复核' for item in model.get('judgments',{}).values())):
            self.status('本题评价生成不完整，使用已保存音频重新生成；保留网页已有选择。')
            from audio_lab.task_context import capture_context
            context_path=self.audio_folder/'task_context.json'
            try:context=json.loads(context_path.read_text(encoding='utf-8'))
            except (OSError,ValueError):context={}
            # Identity was verified above. Keep this question's previously
            # accepted transcript instead of degrading it with a later OCR
            # pass over compressed/settling remote pixels.
            if not context.get('supported_english_text'):
                context=capture_context(self.detector,self.last_image,self.identity,self.audio_folder)
            self.context_saved=context.get('supported_english_text',False)
            self.log('rating_context_recovered',supported=self.context_saved,
                     target_text=context.get('target_text',''))
            if not self.recover_saved_decisions():
                errors=model.get('pipeline',{}).get('stage_errors',{})
                if errors and set(errors)=={'decisions'}:
                    raise RuntimeError('目标正文或评价依据仍未读清，保留录音和模型结果，继续重新识别正文。')
                self.analysis_done.clear()
                self.analysis_thread=threading.Thread(target=self.finish_audio_and_analyze,daemon=True)
                self.analysis_thread.start()
                while not self.analysis_done.is_set():
                    self.recovery_wait_step()
                    self.mouse.wait_observation(.2)
        self.remote_question_changed=False
        self.inspect_ratings()
        return True

    def recover_failed_capture(self):
        """Revalidate retained PCM after bounded retries, without new playback."""
        from audio_lab.capture_recovery import recover_capture
        from playback import CaptureRepairPending,CaptureRepairFailed
        from rating_reader import question_marker
        self.stop_recovery_observers()
        self.stop_audio()
        self.refresh_observation_context()
        expected=self.comparison_record.data.get('question_marker') or getattr(self,'question_marker',())
        self.identify()
        observed=question_marker(getattr(self.detector,'last_task_lines',[]))
        # identify updates pre-capture metadata; restore the immutable origin.
        self.question_marker=expected
        self.comparison_record.update(question_marker=expected)
        relation=self.identity_relation(expected,observed)
        if relation=='different':
            self.mouse.wait_observation(.5)
            self.identify()
            confirmation=question_marker(getattr(self.detector,'last_task_lines',[]))
            self.question_marker=expected
            self.comparison_record.update(question_marker=expected)
            if confirmation==observed and self.identity_relation(expected,confirmation)=='different':return False
        if relation!='same':raise CaptureRepairPending('录音已保留，正在等待明确的本题身份；未重播。')
        try:source=recover_capture(self.audio_folder)
        except (OSError,ValueError) as exc:
            # Startup can stop before await_chain writes the first timeline.
            # This is an incomplete preparation, not proof every saved capture
            # is irreparable. The same-question resume path preserves the old
            # PCM and owns the one complete recapture budget.
            if ((self.audio_folder/'whole.wav').exists()
                    and not (self.audio_folder/'timeline.jsonl').exists()
                    and getattr(self,'capture_replays_used',0)<1):
                self.log('capture_preparation_recovery',reason=str(exc))
                return self.resume_incomplete_question()
            if self.repair_failed_recorder_once(str(exc)):return True
            if 'B:' in str(exc) and self.repair_b_capture(str(exc)):
                self.capture_validation_failure=None
                self.log('capture_validation_passed',repaired_player='B',resumed=True)
                self.on_first_round_complete()
                return True
            raise CaptureRepairFailed('本题所有保存录音均未通过校验，已停止；原始资料保留。'+str(exc)) from exc
        self.capture_validation_failure=None
        self.log('capture_validation_passed',restored_source=str(source))
        self.log('capture_repair_validated',recording_preserved=True,restored_source=str(source))
        self.on_first_round_complete()
        return True

    def repair_failed_recorder_once(self,reason):
        """Restart a demonstrably failed recorder once, not another OCR loop."""
        try:status=json.loads((self.audio_folder/'capture_status.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):status={}
        if (status.get('state')!='failed' and not getattr(self,'capture_process_failure',False)
                or getattr(self,'recorder_repairs_used',0)>=1):return False
        self.recorder_repairs_used=1
        self.verify_recovery_identity()
        self.quiet_players()
        self.verify_recovery_identity()
        archives=list((self.audio_folder/'recovery_attempts').glob('failed_*'))
        number=max([int(p.name[7:]) for p in archives if p.name[7:].isdigit()]+[0])+1
        self.status('录音设备或进程已中断，保留原资料，重新连接当前音频设备后自动补录本题。')
        self.on_first_round_retry(number,reason)
        self.capture_process_failure=False
        self.capture_repair_pending=False
        self.capture_validation_failure=None
        self.capture_replays_used=max(1,getattr(self,'capture_replays_used',0))
        _,readings=self.observe_players()
        self.log('capture_device_restarted',attempt=self.recorder_repairs_used,archive_number=number)
        self.confirmed_first_round(readings)
        self.on_first_round_complete()
        return True

    def resume_incomplete_question(self):
        """Resume a pre-analysis failure in its original question/session."""
        from audio_lab.capture_recovery import recover_capture
        from playback import CaptureRepairFailed
        from workflow import LocationUnconfirmed
        from rating_reader import question_marker
        self.stop_recovery_observers()
        self.stop_audio()
        self.refresh_observation_context()
        expected=self.comparison_record.data.get('question_marker') or getattr(self,'question_marker',())
        # identify may refresh control geometry, but must not relabel old PCM.
        self.capture_repair_pending=True
        try:
            _,readings=self.identify()
            observed=question_marker(getattr(self.detector,'last_task_lines',[]))
            if expected:
                relation=self.identity_relation(expected,observed)
                if relation=='different':
                    self.mouse.wait_observation(.5)
                    self.identify()
                    confirmation=question_marker(getattr(self.detector,'last_task_lines',[]))
                    if confirmation==observed and self.identity_relation(expected,confirmation)=='different':return False
                if relation!='same':raise LocationUnconfirmed('本题身份尚未确认，保留当前会话等待重新采样。')
        finally:
            self.capture_repair_pending=False
        if (self.audio_folder/'whole.wav').exists():
            try:source=recover_capture(self.audio_folder)
            except (OSError,ValueError) as exc:
                # Preparation failures have no playback journal. Confirm reset
                # controls before spending the full-recording repair budget.
                # If preparation still fails, the bounded page recovery owns it.
                if not (self.audio_folder/'timeline.jsonl').exists():
                    self.quiet_players()
                    _,prepared=self.observe_players()
                    self.prepare_first_round(prepared,force=True)
                if self.repair_failed_recorder_once(str(exc)):return self.recover_current_question()
                if 'B:' in str(exc) and self.repair_b_capture(str(exc)):
                    self.capture_validation_failure=None
                    self.on_first_round_complete()
                    return self.recover_current_question()
                if getattr(self,'capture_replays_used',0)>=1:
                    raise CaptureRepairFailed('本题已使用一次录音修复，仍缺少完整证据：'+str(exc)) from exc
                self.capture_replays_used=1
                self.on_first_round_retry(1,str(exc))
            else:
                self.capture_validation_failure=None
                self.log('capture_repair_validated',restored_source=str(source),recording_preserved=True)
                self.on_first_round_complete()
                return self.recover_current_question()
        else:
            self.on_players_ready()
        self.capture_recovery_identity(self.last_image)
        _,readings=self.observe_players()
        self.log('same_question_resumed',recording_preserved=True,replays_used=getattr(self,'capture_replays_used',0))
        self.confirmed_first_round(readings)
        self.on_first_round_complete()
        return self.recover_current_question()

    def mid_rating_review(self):
        from workflow import LocationUnconfirmed
        from rating_reader import question_marker
        self.status('前几项已核对，回到本题音频区短暂复听，再继续按顺序评价。')
        self.log('mid_rating_review_start')
        proof=getattr(self,'recovery_identity',None)
        if not proof:raise RuntimeError('缺少本题身份依据，未执行中途复听。')
        for _ in range(8):
            image=self.snapshot()
            self.mouse.scroll(image.shape,down=False,notches=self.rng.randint(3,5))
            try:
                self.identify()
                expected=dict(proof.get('marker',()))
                marker=dict(question_marker(getattr(self.detector,'last_task_lines',[])))
                if expected and not expected.keys()<=marker.keys():continue
                break
            except LocationUnconfirmed:continue
        else:raise RuntimeError('返回音频区后未确认播放器，停止本题。')
        self.verify_recovery_identity()
        original=(self.settings.short_count,self.settings.short_min,self.settings.short_max)
        self.review_in_progress=True
        try:
            self.settings.short_count=1
            self.settings.short_min=.6
            self.settings.short_max=1.4
            self._opening_previews()
        finally:
            self.settings.short_count,self.settings.short_min,self.settings.short_max=original
            self.review_in_progress=False
        self.log('mid_rating_review_end')

    def verify_scrolled_transition(self,marker,image,scrolls):
        """Verify controls below a retained header, then revisit that exact header."""
        import numpy as np
        from vision import scene_difference
        if not marker or set(dict(marker))!={'prompt','run'}:return False
        prior=None
        for attempt in range(6):
            targets,_,_=self.detector.transition_players(image,fallback=True)
            if {'A','B'}<=targets.keys():
                if prior is not None and prior.shape==image.shape and scene_difference(prior,image)<2:
                    self.navigation_scroll(image.shape,down=False,notches=scrolls*2)
                    self.mouse.wait_observation(.3)
                    current=self.snapshot()
                    actual=self.detector.read_question_marker(current,fresh=True)
                    verified=(tuple(actual or ())==tuple(marker) and
                        getattr(self.detector,'last_marker_consensus',False) is True)
                    self.log('refresh_scrolled_header_recheck',expected=marker,observed=actual,verified=verified)
                    return verified
                prior=image.copy();self.mouse.wait_observation(.5)
            elif scrolls<4:
                self.navigation_scroll(image.shape,down=True,notches=2);scrolls+=1;prior=None
            else:return False
            image=self.snapshot()
        return False

    def wait_for_next_question(self):
        import numpy as np
        from rating_reader import question_marker,refresh_selections,marker_changed
        from rating_reader import submit_enabled
        from remote_ratings import SubmissionIncomplete,same_layout,submission_missing_rows
        from vision import scene_difference
        self.status('Submit 已点击，正在观察自动换题。')
        previous=dict(getattr(self,'question_marker',()))
        began=time.monotonic();deadline=began+90
        candidate=None;candidate_marker=None;stable_since=None;reset_samples=0;navigating=False
        marker_evidence=None
        transition_misses=0
        transition_scrolls=0
        retained_transition_marker=None
        form_reset_confirmed=False
        verified_marker=None
        partial_missing=None;partial_since=None;form_samples=0
        dialog_failures=0
        while time.monotonic()<deadline:
            self.mouse.wait_observation(.15)
            image=self.grab(self.hwnd)[0]
            # A confirmation modal must be resolved before scrolling or using
            # dimmed underlying form pixels as a reset/new-question signal.
            from same_rating_dialog import handle_dialog
            from remote_ratings import ReviewPending
            try:
                dialog_visible=handle_dialog(self,image)
                self.justification_review_reason=''
                dialog_failures=0
            except ReviewPending as exc:
                self.justification_review_reason=str(exc)
                dialog_failures+=1
                self.comparison_record.update(justification_review_status={
                    'state':'blocked','attempt':dialog_failures,'reason':str(exc)})
                self.log('justification_review_blocked',attempt=dialog_failures,reason=str(exc))
                progress=getattr(self,'question_progress',None)
                if progress is not None:
                    progress.save('submit_pending',label='理由未填写 · 输入复核未通过',
                                  subphase='justification',justification_error=str(exc))
                self.status(str(exc))
                if dialog_failures>=3:
                    from remote_ratings import JustificationBlocked
                    raise JustificationBlocked('理由输入复核连续 3 次未通过，已保留弹窗和录音并停止自动尝试：'+str(exc)) from exc
                self.mouse.wait_observation(1)
                dialog_visible=True
            if dialog_visible:
                began=time.monotonic();deadline=began+90
                continue
            self.waiting_cursor_step(image)
            # At the submitted form, two frames of cleared selections are a
            # cheaper navigation signal than repeatedly OCRing an absent
            # header. Identity and player checks still happen after scrolling.
            old=getattr(self,'submitted_screen',{}).get('rows',[])
            if old and not navigating:
                current=refresh_selections(image,old)
                selected=[r['key'] for r in old if r.get('selection_state')=='selected']
                cleared=[r for r in current if r['key'] in selected and r.get('selection_state')=='none']
                if len(selected)>=2 and len(cleared)==len(selected):
                    reset_samples+=1
                    if reset_samples>=2:
                        navigating=True;form_reset_confirmed=True
                        self.log('refresh_form_reset_confirmed',rows=len(cleared))
                        self.navigation_scroll(image.shape,down=False,notches=8)
                    continue
                reset_samples=0
                # Check rejected/partial forms before searching an off-screen
                # header. Two observations suffice to scroll toward the header;
                # scrolling never proves submission and never resubmits.
                missing=submission_missing_rows(old,current)
                rejected=(missing and not submit_enabled(image,self.submitted_screen.get('submit_boxes',[]))
                          and same_layout(getattr(self,'submitted_image',image),image,old))
                if rejected:
                    if partial_missing!=missing:partial_missing=missing;partial_since=time.monotonic()
                    elif time.monotonic()-partial_since>=1.0:raise SubmissionIncomplete(missing)
                    continue
                partial_missing=None;partial_since=None
                form_samples+=1
                if form_samples<2:continue
                navigating=True
                self.log('refresh_header_search',reason='post_submit_observation_complete')
                self.navigation_scroll(image.shape,down=False,notches=6)
                continue
            reader=getattr(self.detector,'read_question_marker',None)
            # Scrolling and new ID widths invalidate the old tiny text boxes.
            # Read the full current header at the submission boundary.
            unchanged_header=False
            if marker_evidence is not None and candidate is not None and candidate.shape==image.shape:
                x,y,right,bottom=marker_evidence
                unchanged_header=np.array_equal(candidate[y:bottom,x:right],image[y:bottom,x:right])
            if unchanged_header and verified_marker==candidate_marker:
                marker=candidate_marker
                self.log('refresh_marker_pixels_verified',marker=marker)
            else:
                marker=reader(image,fresh=True) if reader else None
            observation=(tuple(marker) if isinstance(marker,(tuple,list)) else None)
            if observation!=getattr(self,'last_submit_marker_observation',None):
                self.last_submit_marker_observation=observation
                self.log('refresh_marker_observed',previous=list(previous.items()),observed=marker,
                         form_reset=form_reset_confirmed)
            targets=None
            if not isinstance(marker,(tuple,list)) or not marker:
                targets,_,_=self.detector.detect(image)
                marker=question_marker(getattr(self.detector,'last_task_lines',[]))
            changed=marker_changed(previous,marker,form_reset=form_reset_confirmed)
            if changed:
                retained_transition_marker=marker
                if verified_marker!=marker:
                    if targets is None:
                        player_check_started=time.monotonic()
                        fast_transition=getattr(self.detector,'fast_transition_players',False) is True
                        if fast_transition:
                            targets,_,_=self.detector.transition_players(image,fallback=False)
                            if not {'A','B'}<=targets.keys():
                                transition_misses+=1
                                if transition_misses<3:
                                    self.log('refresh_waiting_for_controls',attempt=transition_misses,players=list(targets))
                                    if transition_misses==2:
                                        self.log('refresh_controls_navigation',direction='down',notches=2,
                                                 reason='new_header_verified_controls_missing',players=list(targets))
                                        self.navigation_scroll(image.shape,down=True,notches=2)
                                        transition_scrolls+=1
                                    else:self.mouse.wait_observation(.3)
                                    continue
                                targets,_,_=self.detector.detect(image)
                        else:targets,_,_=self.detector.detect(image)
                        self.log('refresh_player_verification',seconds=round(time.monotonic()-player_check_started,3),
                                 players=list(targets))
                    if not {'A','B'}<=targets.keys():
                        if self.replace_failed_media(image):
                            candidate=None;candidate_marker=None;stable_since=None
                            deadline=time.monotonic()+90
                            continue
                        if transition_scrolls>=4:
                            self.log('refresh_controls_search_exhausted',marker=marker,players=list(targets),
                                     scrolls=transition_scrolls)
                            raise RuntimeError('新题号已识别，但响应播放器仍未完整露出；下滚定位已到上限，保留提交记录，不重复提交。')
                        self.log('refresh_controls_navigation',direction='down',notches=2,
                                 reason='new_header_verified_controls_missing',players=list(targets))
                        self.navigation_scroll(image.shape,down=True,notches=2)
                        transition_scrolls+=1
                        continue
                    verified_marker=marker
                    lines=getattr(self.detector,'last_marker_lines',None)
                    if isinstance(lines,list) and lines:
                        import re
                        anchors=[np.asarray(q) for q,text,score in lines if score>=.75 and
                            re.search(r'Pr[o0]mpt|Pzompt|Run\s*#',text,re.I)]
                        # Include split digit boxes on the same header row.
                        if anchors:
                            top=min(q[:,1].min() for q in anchors);bottom=max(q[:,1].max() for q in anchors)
                            lines=[entry for entry in lines if top-4<=np.asarray(entry[0])[:,1].mean()<=bottom+4]
                        points=np.concatenate([np.asarray(q) for q,_,_ in lines])
                        x,y=points.min(axis=0);right,bottom=points.max(axis=0)
                        marker_evidence=(max(0,int(x)-4),max(0,int(y)-4),
                            min(image.shape[1],int(right)+5),min(image.shape[0],int(bottom)+5))
                if candidate is not None and candidate_marker==marker and candidate.shape==image.shape and scene_difference(candidate,image)<2:
                    if time.monotonic()-stable_since>=.5:
                        self.log('next_question_ready',marker=marker)
                        observation=self.comparison_record.data.get('submission_observation',{})
                        self.comparison_record.update(submission_observation={**observation,'server_success_verified':True,
                            'result':'next_page_observed','next_question_confirmed':True,
                            'verification':'changed_question_marker_and_stable_players',
                            'note':'根据提交后题号变化和稳定播放器确认进入下一题；未直接读取服务器响应。'})
                        progress=getattr(self,'question_progress',None)
                        if progress is not None:progress.page_changed(marker,submission_observed=True)
                        self.save_completion_timing(refresh_complete=True)
                        return
                else:stable_since=time.monotonic()
                candidate=image.copy();candidate_marker=marker
                continue
            if transition_scrolls and (not marker or 'prompt' not in dict(marker)):
                self.log('refresh_controls_header_lost',scrolls=transition_scrolls)
                if self.verify_scrolled_transition(retained_transition_marker,image,transition_scrolls):
                    marker=retained_transition_marker
                    self.log('next_question_ready',marker=marker)
                    observation=self.comparison_record.data.get('submission_observation',{})
                    self.comparison_record.update(submission_observation={**observation,
                        'server_success_verified':True,'result':'next_page_observed',
                        'next_question_confirmed':True,
                        'verification':'stable_players_and_revisited_exact_header'})
                    progress=getattr(self,'question_progress',None)
                    if progress is not None:progress.page_changed(marker,submission_observed=True)
                    self.save_completion_timing(refresh_complete=True)
                    return
                raise RuntimeError('下滚定位播放器后新题号已移出视野，尚未确认换题；保留提交边界，不反复上下滚动或重新提交。')
            candidate=None;candidate_marker=None;stable_since=None;verified_marker=None;marker_evidence=None
            old=getattr(self,'submitted_screen',{}).get('rows',[])
            if old and not navigating:
                current=refresh_selections(image,old)
                missing=submission_missing_rows(old,current)
                if (missing and not submit_enabled(image,self.submitted_screen.get('submit_boxes',[]))
                        and same_layout(getattr(self,'submitted_image',image),image,old)):
                    if partial_missing!=missing:partial_missing=missing;partial_since=time.monotonic()
                    elif time.monotonic()-partial_since>=1.0:raise SubmissionIncomplete(missing)
                else:partial_missing=None;partial_since=None
            incomplete_marker=not marker or 'prompt' in previous and 'prompt' not in dict(marker)
            if incomplete_marker and not navigating and partial_missing is None and time.monotonic()-began>=3:
                # A manual refresh/scroll can move every old row. Search the
                # header without mistaking a missing marker for an old page.
                navigating=True
                self.log('refresh_header_search',reason='question_marker_out_of_view')
                self.navigation_scroll(image.shape,down=False,notches=6)
                continue
            if navigating and incomplete_marker:
                self.navigation_scroll(image.shape,down=False,notches=4)
        raise RuntimeError('页面尚未确认换题，继续观察自动刷新，不重复提交。')

    def navigation_scroll(self,shape,down=True,notches=2):
        if getattr(self,'fast_navigation',False) is True:
            self.mouse.scroll(shape,down=down,notches=notches,quick=True)
        else:self.mouse.scroll(shape,down=down,notches=notches)

    def save_completion_timing(self,refresh_complete=False):
        from task_tracking import timestamp
        record=self.comparison_record
        pipeline=record.data.get('model') or {}
        stages=pipeline.get('pipeline',{}).get('stage_timings',{})
        timings={**record.data.get('timings',{}),
                 'model_evaluation_seconds':pipeline.get('elapsed_seconds'),
                 'transcription_seconds':stages.get('analyzing_asr',stages.get('asr')),
                 'translation_seconds':None,'translation_state':'not_run'}
        key='total_until_next_question_seconds' if refresh_complete else 'total_until_submit_seconds'
        if key not in timings:
            timings[key]=round(time.monotonic()-getattr(self,'task_started_monotonic',record.started),3)
        tracking={**record.data.get('task_tracking',{}),**getattr(self,'task_tracking',{})}
        tracking.setdefault('next_question_confirmed_at' if refresh_complete else 'submit_recorded_at',timestamp())
        record.update(timings=timings,task_tracking=tracking)
        summary={'session':self.audio_folder.name,'started_at':record.data['started_at'],
                 'timings':timings,'task_tracking':tracking,
                 'submission':record.data.get('submission_observation',{})}
        (self.audio_folder/'completion_timing.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        with (AUDIO/'sessions'/'question_timings.jsonl').open('a',encoding='utf-8') as output:
            output.write(json.dumps(summary,ensure_ascii=False)+'\n')
        self.append_task_timeline('next_question_confirmed' if refresh_complete else 'submit_clicked',tracking)

    def append_task_timeline(self,event,tracking=None):
        from task_tracking import timestamp
        entry={'event':event,'recorded_at':timestamp(),'session':self.audio_folder.name,
            'question_marker':getattr(self,'question_marker',()),
            'task_tracking':tracking or getattr(self,'task_tracking',{})}
        with (AUDIO/'sessions'/'task_timeline.jsonl').open('a',encoding='utf-8') as output:
            output.write(json.dumps(entry,ensure_ascii=False)+'\n')

    def __init__(self,*args,**kwargs):
        self.submission_guard=threading.RLock()
        self.question_progress=None
        self.submit_monitor=None
        self.audio_process=None
        self.audio_folder=None
        self.audio_log=None
        self.pipeline_process=None
        self.five_level_task=None
        self.last_capture_at=None
        self.round_captured=False
        self.analysis_started_at=None
        self.chain_finished_at=None
        self.failure_reason=None
        self.analysis_done=threading.Event()
        self.comparison_record=None
        self.analysis_thread=None
        self.rationale_form_ready=threading.Event()
        self.finished=threading.Event()
        self.rating_observer=None
        self.remote_submitted=False
        self.remote_question_changed=False
        self.remote_status='本题评分和具体听感理由在后台准备，完成后填写评价区。'
        super().__init__(*args,**kwargs)
        self.mouse.on_pause=self.input_pause_status
        self.fast_navigation=True
        # Playback sampling stays read-only. Text-guidance mouse movements
        # would invoke the blocking manual-input guard and miss autoplay.
        self.observation_only_playback=True
        self.automatic_recovery=True
        self.settings.replay_min=1
        self.settings.replay_max=2

    def input_pause_status(self,text):
        if text.startswith('远程窗口未获得焦点'):
            model=(self.comparison_record.data.get('model') or {}) if self.comparison_record else {}
            if self.analysis_done.is_set() and model.get('state')=='draft_ready':
                text='本题模型分析已完成，结果已保存；当前仅等待填选焦点。请点击远程窗口标题栏或空白处后松开鼠标，已有文字会保留。'
            elif getattr(self,'capture_active',False):
                text='录音/播放观察继续；自动点击等待远程窗口焦点。请点击标题栏或空白处后松开鼠标。'
            else:
                text='尚未开始录音或分析，正在等待远程窗口焦点。请点击标题栏或空白处后松开鼠标；只移入鼠标不会激活窗口。'
        self.status(text)

    def stop_replays(self):
        return (getattr(self,'remote_submitted',False) or self.analysis_done.is_set() and
                (not getattr(self,'review_in_progress',False) or getattr(self,'recovery_preview_active',False)))

    def replay_count(self):
        longest=max((reading.total or 0 for reading in getattr(self,'known_readings',{}).values()),default=0)
        # Allow a second comparison for longer material while analysis is
        # pending. Completion still interrupts this budget immediately.
        if longest>=15:return min(2,self.settings.replay_max)
        return min(2,super().replay_count())

    def inspect_ratings(self):
        if getattr(self,'five_level_task',None):
            from reference_delivery import fill
            from remote_ratings import JustificationBlocked
            try:return fill(self)
            except (ValueError,RuntimeError,OSError) as exc:
                raise JustificationBlocked('五档听评题保留录音与结果：'+str(exc)) from exc
        from remote_ratings import RatingController
        self.status('模型结果已出，正在填写本题评价与理由。')
        RatingController(self).run()

    def verify_analysis_ready(self):
        if getattr(self,'five_level_task',None):
            from reference_delivery import load_result
            load_result(self.audio_folder)
            return
        from recovery_policy import ModelRecoveryNeeded
        model=(getattr(self,'comparison_record',None).data.get('model') or {})
        errors=model.get('pipeline',{}).get('stage_errors',{})
        if any(stage!='decisions' for stage in errors) or model.get('state') not in ('draft_ready','partial_ready'):
            raise ModelRecoveryNeeded(model.get('reason') or '模型未生成有效结果，保留录音恢复分析')
        judgments=model.get('judgments',{})
        if (errors or judgments.get('overall',{}).get('dominant_factor') is None
                or any(item.get('judgment')=='需复核' for item in judgments.values())):
            # Partial model votes lack the cross-dimension contrasts required
            # by the actual form. Rebuild from saved evidence before navigation.
            if not self.recover_saved_decisions():
                raise RuntimeError('本题完整评价尚未生成，先恢复已保存正文与评价依据；未开始填写或选择主导因素。')

    def prepare_component_recovery(self,component):
        if component=='ocr':
            # A failed OCR call has already disposed its process. Preserve the
            # shared engine identity so observers cannot keep an obsolete engine.
            self.refresh_observation_context()
        elif component=='model':
            self.retry_failed_model_stages=True
        else:
            self.refresh_observation_context()
        self.log('component_recovery',component=component,recording_preserved=True)

    def gaze_point(self,image):
        import math
        zones=((.05,.15,.22,.82),(.34,.65,.15,.28),(.78,.94,.22,.76),(.35,.70,.60,.86))
        previous=getattr(self,'last_park_point',None)
        for _ in range(30):
            zone=self.rng.randrange(len(zones));x1,x2,y1,y2=zones[zone]
            point=(image.shape[1]*self.rng.uniform(x1,x2),image.shape[0]*self.rng.uniform(y1,y2))
            obstructs=any(t.button[0]-15<=point[0]<=t.button[0]+t.button[2]*8 and
                           t.button[1]-20<=point[1]<=t.button[1]+t.button[3]*2 for t in self.targets.values())
            obstructs=obstructs or any(t.label[0]-35<=point[0]<=t.label[0]+t.label[2]+35 and
                t.label[1]-35<=point[1]<=t.label[1]+t.label[3]+35 for t in self.targets.values())
            if not obstructs and (previous is None or math.dist(point,previous)>image.shape[1]*.15):break
        self.last_park_point=point
        return point,zone

    def parked(self,image,target=None):
        if target is None:
            self.log('startup_pointer_kept',reason='recognition_before_any_decorative_mouse_move')
            return
        point,zone=self.gaze_point(image)
        if target is None:self.mouse.move(point,image.shape,quick=True)
        else:self.mouse.observation_glide(point,image.shape)
        self.next_gaze_at=time.monotonic()+self.rng.uniform(3,7)
        self.log('mouse_park',point=list(point),zone=zone,target=target.name if target else 'start')

    def playback_guidance(self,image,readings,now):
        """Keep the pointer stationary while the recorded audio plays."""
        return

    def capture_recovery_identity(self,image):
        super().capture_recovery_identity(image)
        proof=getattr(self,'recovery_identity',None)
        if proof and self.comparison_record:
            from audio_lab.task_context import WAVEFORM_METHOD
            self.comparison_record.update(question_visual_signature={
                key:value.tolist() for key,value in proof.get('waveforms',{}).items() if key in ('A','B')},
                question_visual_signature_method=WAVEFORM_METHOD)

    def click(self, name, fast=False):
        if getattr(self,'remote_submitted',False):
            from question_progress import SubmissionPending
            raise SubmissionPending('已记录 Submit，先确认结果；不再点击旧题音频。')
        result=super().click(name,fast=fast)
        if name==self.settings.player_order[0] and not self.round_captured and self.audio_folder:
            # Discard observations of a round already in progress at startup.
            # The WAV retains its original time origin; only the complete
            # restarted round is used as segmentation evidence.
            (self.audio_folder/'timeline.jsonl').write_text('',encoding='utf-8')
        return result

    def snapshot(self):
        from worker_watch import pulse
        pulse('recorded_page_snapshot')
        from assistant import u
        if (u.GetAsyncKeyState(0x74)&0x8000 or
                u.GetAsyncKeyState(0x11)&0x8000 and u.GetAsyncKeyState(0x52)&0x8000):
            self.rating_identity_dirty=True
        self.mouse.check_observation()
        image,geometry=self.grab(self.hwnd)
        captured_at=time.monotonic()
        monitor=getattr(self,'submit_monitor',None)
        if monitor is not None:monitor.observe_frame(image,geometry)
        self.last_image=image
        self.last_capture_at=captured_at
        return image

    def publish_rating_screen(self,screen,image):
        monitor=getattr(self,'submit_monitor',None)
        if monitor is None:return
        from assistant import client
        monitor.publish(screen,image,client(self.hwnd))

    def note_submission(self,actor,screen,image,evidence):
        """One shared boundary for manual and automatic Submit attempts."""
        with self.submission_guard:
            if self.remote_submitted or self.remote_question_changed:return False
            progress=getattr(self,'question_progress',None)
            if progress is not None and not progress.submitted(actor,evidence):return False
            self.submitted_screen={**screen};self.submitted_image=image.copy()
            # Mark pending before any further worker can dispatch an old action.
            self.remote_submitted=True
            self.capture_repair_pending=False;self.pending_review=False
            self.comparison_record.save_remote({},str(evidence),submit_clicked=True,confirm_auto=False)
            self.comparison_record.update(submission_observation={
                **self.comparison_record.data.get('submission_observation',{}),
                'actor':actor,'result':'pending','click_evidence':evidence,
                'note':'已记录提交尝试；等待页面结果，尚未确认处理成功。'})
            self.remote_status='已记录'+('你的' if actor=='user' else '助手的')+' Submit，正在确认结果和下一题。'
            self.status(self.remote_status)
            self.log('submission_pending',actor=actor,evidence=evidence)
            self.save_completion_timing()
            return True

    def prepare_audio_session(self):
        self.audio_folder=AUDIO/'sessions'/('integrated_'+self.directory.name)
        self.audio_folder.mkdir(parents=True)
        write_json(self.audio_folder/'session.json',{'player_order':list(self.settings.player_order),
            'segmentation_version':'observed-player-events-v1',
            'task_type':'ab_only' if len(self.settings.player_order)==2 else 'reference_ab'})
        self.comparison_record=ComparisonRecord(self.audio_folder,AUDIO/'sessions'/'feedback_library.jsonl')
        from question_progress import QuestionProgress
        from submit_monitor import ManualSubmitMonitor
        self.question_progress=QuestionProgress(self.comparison_record)
        self.submit_monitor=ManualSubmitMonitor(self)
        self.submit_monitor.thread.start()
        self.comparison_record.update(task_tracking=getattr(self,'task_tracking',{}))
        self.append_task_timeline('attempt_started')
        write_json(self.audio_folder/'capture_status.json',{
            'state':'preparing','seconds':0,'note':'正在确认题型、播放器和计时，尚未启动录音。'})

    def on_players_ready(self):
        # A missing Prompt is not a valid original identity. Locate its header
        # before capture, rather than bind all later questions to a Run alone.
        for _ in range(5) if self.audio_folder else ():
            if dict(getattr(self,'question_marker',())).get('prompt'):break
            self.mouse.scroll(self.last_image.shape,down=False,notches=2)
            self.identify()
        else:
            if self.audio_folder:raise RuntimeError('正在读取完整 Prompt 题号，尚未开始录音。')
        if self.audio_folder:self.capture_recovery_identity(self.last_image)
        self.status('播放器已确认，正在准备录音；设备就绪后开始完整首轮播放。')
        self.start_audio()
        self.log('recording_ready',player_order=list(self.settings.player_order))

    def start_audio(self):
        from uuid import uuid4
        process=getattr(self,'audio_process',None)
        if process is not None and process.poll() is None:
            if getattr(self,'capture_active',False):return
            raise PlaybackEvidenceError('旧录音进程尚未退出，保留原录音等待恢复。')
        if (self.audio_folder/'whole.wav').exists():
            raise PlaybackEvidenceError('已有录音尚未归档，未覆盖原录音；继续同题恢复。')
        self.capture_id=uuid4().hex
        self.capture_active=False
        launched=time.monotonic()
        write_json(self.audio_folder/'capture_status.json',{'state':'preparing','capture_id':self.capture_id,'seconds':0})
        for name in ('STOP','FOLLOW_STOP','follow_request.json','live_follow.json'):
            (self.audio_folder/name).unlink(missing_ok=True)
        self.audio_log=(self.audio_folder/'audio_error.log').open('w',encoding='utf-8')
        self.audio_process=subprocess.Popen([str(AUDIO/'.venv'/'Scripts'/'python.exe'),str(AUDIO/'live_capture.py'),
            '--folder',str(self.audio_folder),'--capture-id',self.capture_id],stdout=subprocess.DEVNULL,stderr=self.audio_log,creationflags=subprocess.CREATE_NO_WINDOW)
        self.follow_log=(self.audio_folder/'live_follow.log').open('w',encoding='utf-8')
        self.follow_process=subprocess.Popen([str(AUDIO/'.venv'/'Scripts'/'python.exe'),str(AUDIO/'live_follow.py'),str(self.audio_folder)],
            stdout=self.follow_log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            if self.event.is_set(): raise RuntimeError('录音启动已取消。')
            try:
                data=json.loads((self.audio_folder/'capture_status.json').read_text(encoding='utf-8'))
                if data.get('capture_id')==self.capture_id:
                    if data['state']=='failed': raise PlaybackEvidenceError(data.get('error','录音失败'))
                    if (data.get('state')=='recording' and data.get('seconds',0)>0
                            and data.get('audio_zero_monotonic',0)>=launched-1):
                        self.audio_zero=data['audio_zero_monotonic']
                        self.capture_active=True
                        self.capture_process_failure=False
                        return
            except (OSError,ValueError): pass
            if self.audio_process.poll() is not None: raise PlaybackEvidenceError('录音进程退出，请检查audio_error.log。')
            time.sleep(.1)
        raise RuntimeError('录音设备启动未完成，未启动点击。')

    def preview(self,image,readings,message):
        super().preview(image,readings,message)
        if self.audio_folder and hasattr(self,'audio_zero') and not self.round_captured and readings:
            for name,r in readings.items():
                if r.state=='active' and r.current is None:
                    path=self.audio_folder/f'timer_unreadable_{name}.png'
                    if not path.exists():
                        cv2.imwrite(str(path),image)
                        self.log('timer_unreadable',target=name,attempts=getattr(self.detector,'timer_failures',{}).get(name,[]))
            active=[n for n,r in readings.items() if r.state=='active']
            label=active[0] if len(active)==1 else ('idle' if all(r.state=='idle' for r in readings.values()) else 'unknown')
            self.current_player=active[0] if len(active)==1 else None
            row={'audio_seconds':max(0,(self.last_capture_at or time.monotonic())-self.audio_zero),
                 'label':label,'readings':{n:asdict(r) for n,r in readings.items()}}
            if getattr(self,'capture_id',None):row['capture_id']=self.capture_id
            with (self.audio_folder/'timeline.jsonl').open('a',encoding='utf-8') as out:
                out.write(json.dumps(row,ensure_ascii=False)+'\n')
            write_json(self.audio_folder/'first_round_live.json',{
                'current_player':self.current_player,'audio_seconds':row['audio_seconds'],
                'player_order':list(self.settings.player_order),'readings':row['readings']})
            self.check_capture_signal(readings)

    def check_capture_signal(self,readings):
        """Warn from recorded PCM evidence; a quiet opening alone is not fatal."""
        if getattr(self,'capture_active',False):
            process=getattr(self,'audio_process',None)
            if process is not None and process.poll() is not None:
                self.capture_process_failure=True
                try:details=json.loads((self.audio_folder/'capture_status.json').read_text(encoding='utf-8')).get('error','录音进程已退出')
                except (OSError,ValueError):details='录音进程已退出'
                self.log('capture_process_exited',reason=details)
                raise PlaybackEvidenceError('录音进程中断，停止本轮播放跟踪并自动恢复：'+details)
        active=[r for r in readings.values() if r.state=='active' and r.current is not None and r.current>=3]
        if not active or not self.audio_folder:return
        try:info=json.loads((self.audio_folder/'capture_status.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):return
        if info.get('nonzero_samples_total')==0:
            warning='画面正在播放，但录音尚未收到声音：'+info.get('device','当前输出设备')+'。请核对向日葵远程声音；开头静音会继续观察。'
            if not getattr(self,'capture_signal_warning',False):
                self.log('capture_signal_warning',device=info.get('device'),captured_seconds=info.get('seconds'))
            self.capture_signal_warning=True
            self.status(warning)
        elif info.get('nonzero_samples_total',0)>0:
            self.capture_signal_warning=False

    def capture_question_marker(self,image):
        """Bind PCM to full IDs, never an OCR fragment such as Prompt 1."""
        from rating_reader import question_marker
        from workflow import LocationUnconfirmed
        lines=getattr(self.detector,'last_task_lines',[])
        marker=question_marker(lines)
        def complete(value):
            ids=dict(value)
            return all(isinstance(ids.get(key),str) and len(ids[key])>=5 for key in ('prompt','run'))
        if complete(marker):return marker
        reader=getattr(self.detector,'read_question_marker',None)
        observed=reader(image,fresh=True) if callable(reader) else ()
        if not isinstance(observed,(tuple,list)) or not complete(observed):
            from vision import relocate_reference
            anchor=getattr(self.detector,'search_input_anchor',None)
            # The header may have scrolled above the viewport while finding
            # A/B below a long body. Bind to the header read during THIS
            # search only when both its waveform and transcript pixels still
            # match the current frame. Never reuse a prior question marker.
            if (isinstance(anchor,dict) and complete(anchor.get('marker',()))
                    and all(dict(anchor['marker']).get(key)==value for candidate in (marker,observed)
                            if isinstance(candidate,(tuple,list)) for key,value in candidate)
                    and relocate_reference(image,anchor) is not None):
                self.log('capture_marker_from_scroll_evidence',verified=anchor['marker'],
                         basis='same_reference_waveform_and_transcript_pixels')
                if getattr(self,'audio_folder',None):
                    cv2.imwrite(str(self.audio_folder/'origin_header_page.png'),anchor['source_image'])
                return tuple(anchor['marker'])
            raise LocationUnconfirmed('完整题号尚未读清，保留本题会话，重新读取原始题号区域；尚未开始录音。')
        native=getattr(self.detector,'last_marker_lines',[])
        if dict(question_marker(native))==dict(observed):
            self.detector.last_task_lines=[row for row in lines if not question_marker([row])]+native
        self.log('capture_marker_refined',original=marker,verified=observed)
        return tuple(observed)

    def identify(self):
        if hasattr(self.detector,'_detect'):self.detector.recognition_wait=self.recognition_wait
        image,readings=super().identify()
        if self.audio_folder and not self.round_captured and not getattr(self,'capture_repair_pending',False):
            from rating_reader import question_marker
            self.question_marker=self.capture_question_marker(image)
            from reference_delivery import task_profile
            self.five_level_task=task_profile(getattr(self.detector,'last_task_lines',[]))
            if not self.five_level_task:
                current_lines=self.detector.ui_lines(image,max_aspect=120)
                self.five_level_task=task_profile(current_lines)
                from reference_delivery import five_level_options_seen
                if not self.five_level_task and five_level_options_seen(current_lines):
                    raise RuntimeError('检测到五档题但未确认实际评分要求，保留截图；不套用旧评分管线。')
            metadata={'player_order':list(self.settings.player_order),
                'segmentation_version':'observed-player-events-v1',
                'task_type':'ab_only' if len(self.settings.player_order)==2 else 'reference_ab',
                'mode_detection':'automatic','evidence':getattr(self.detector,'last_mode_evidence',[]),
                'question_marker':self.question_marker,'task_tracking':getattr(self,'task_tracking',{})}
            if self.five_level_task:
                metadata['question_variant']=self.five_level_task
                self.log('task_variant_identified',variant=self.five_level_task)
                # Load local audio weights while reading context/listening;
                # this starts no playback and waits for no mouse ownership.
                from five_level_worker import get_worker
                get_worker()
            write_json(self.audio_folder/'session.json',metadata)
            self.comparison_record.update(task_type=metadata['task_type'],player_order=metadata['player_order'],
                mode_evidence=metadata['evidence'],question_marker=self.question_marker)
            if not getattr(self,'mode_saved',False):
                self.append_task_timeline('question_identified')
                self.mode_saved=True
            cv2.imwrite(str(self.audio_folder/'page.png'),image)
            if self.identity:
                x,y,w,h=self.identity
                cv2.imwrite(str(self.audio_folder/'target_text_crop.png'),image[y:y+h,x:x+w])
            if not getattr(self,'context_saved',False):
                if self.five_level_task in ('naturalness_five_level','scene_fit_five_level'):
                    from reference_delivery import read_context
                    context=read_context(self.detector,image,self.targets,self.five_level_task,self.audio_folder)
                else:
                    from audio_lab.task_context import capture_context
                    context=capture_context(self.detector,image,self.identity,self.audio_folder)
                self.transcript_context=context
                self.context_saved=context.get('supported_english_text',False)
                self.log('task_context',target_text=context.get('target_text',''),supported=context.get('supported_english_text',False))
        return image,readings

    def on_first_round_complete(self):
        if not self.round_captured:
            self.round_captured=True
            self.chain_finished_at=time.monotonic()
            # Closing the recorder and model startup must not delay replay clicks.
            self.analysis_thread=threading.Thread(target=self.finish_audio_and_analyze,daemon=True)
            self.analysis_thread.start()
            # Independent read-only observer catches answers during analysis;
            # its own OCR instance never shares mutable playback OCR state.
            # The form owner reads selections once results are ready.
            # Avoid concurrent full-form OCR while the model is running.
            self.rating_observer=None
            # The UI owner prepares the form on every completed capture path,
            # including same-question repairs and short-listening-disabled runs.
            self.prefetch_rating_form()

    def validate_first_round(self):
        if not self.audio_folder:return
        from audio_lab.segment_session import segment,CaptureUnavailable
        began=time.monotonic()
        # Leave actual recorded tail silence before closing the WAV. Do not
        # start model workers on a recording that cannot even be segmented.
        self.mouse.wait_observation(1.5)
        self.stop_audio()
        self.mouse.check_observation()
        try:
            segment(self.audio_folder)
        except CaptureUnavailable:
            raise
        except ValueError as exc:
            # Re-read retained evidence/archives before spending the one
            # permitted new recording. Restores a whole validated attempt,
            # never mixes players or clocks from different recordings.
            from audio_lab.capture_recovery import recover_capture
            try:source=recover_capture(self.audio_folder)
            except (OSError,ValueError):pass
            else:
                self.capture_validation_failure=None
                self.log('capture_validation_passed',restored_source=str(source),recording_preserved=True)
                return
            self.capture_validation_failure=str(exc)
            self.log('capture_validation_failed',reason=str(exc))
            if str(exc).startswith('B:'):
                if self.repair_b_capture(str(exc)):
                    self.capture_validation_failure=None
                    self.log('capture_validation_passed',repaired_player='B')
                    return
            # Let confirmed_first_round perform its existing bounded full
            # replay if a targeted repair could not validate the recording.
            raise PlaybackEvidenceError('录音证据核验未通过，转入自动重录：'+str(exc)) from exc
        self.capture_validation_failure=None
        self.log('capture_validation_passed',seconds=round(time.monotonic()-began,3))

    def repair_b_capture(self,reason):
        """Replay B only; preserve A and each recording's independent clock."""
        from audio_lab.single_player_repair import prefix_capture,install_repair
        from audio_lab.segment_session import segment
        from playback import CaptureRepairPending
        folder=self.audio_folder
        try:prefix_capture(folder)
        except (OSError,ValueError) as exc:
            self.log('player_repair_prefix_unavailable',target='B',reason=str(exc))
            return False
        metadata=json.loads((folder/'session.json').read_text(encoding='utf-8'))
        # Two independent B captures, each with its own recorder and timeline.
        for attempt in range(getattr(self,'b_capture_repairs_used',0),2):
            self.mouse.check_observation()
            self.verify_recovery_identity()
            self.quiet_players()
            self.verify_recovery_identity()
            _,readings=self.observe_players()
            self.prepare_first_round(readings,force=True)
            if readings['B'].state!='idle' or any(r.state=='active' for r in readings.values()):
                self.log('player_repair_not_idle',target='B')
                return False
            self.b_capture_repairs_used=attempt+1
            replay=folder/'player_repairs'/f'B_{time.time_ns()}'
            replay.mkdir(parents=True)
            write_json(replay/'session.json',{**metadata,'player_order':['B'],
                'capture_kind':'single_player_repair'})
            self.status(f'B 计时证据不足，保留 A，仅从头补录 B（{attempt+1}/2）；完成后自动继续评分提交。')
            self.log('player_repair_started',target='B',attempt=attempt+1,folder=str(replay),reason=reason)
            names=('audio_folder','audio_process','audio_log','follow_process','follow_log',
                   'capture_id','capture_active','audio_zero','last_capture_at',
                   'first_round_successor','validation_prepared_tracker','capture_signal_warning')
            missing=object();saved={n:getattr(self,n,missing) for n in names}
            try:
                self.audio_folder=replay
                self.audio_process=None;self.audio_log=None
                self.follow_process=None;self.follow_log=None
                self.last_capture_at=None
                self.first_round_successor=None;self.validation_prepared_tracker=None
                for cache in ('timer_history','player_read_cache','timer_failures'):
                    value=getattr(self.detector,cache,None)
                    if isinstance(value,dict):value.pop('B',None)
                self.start_audio()
                # Capture literal stopped-origin frames before pressing Play.
                self.observe_players()
                self.mouse.wait_observation(.25)
                self.observe_players()
                self.start_and_wait('B',('B',))
                self.mouse.wait_observation(1.5)
                self.stop_audio()
                segment(replay)
            except (PlaybackEvidenceError,CaptureRepairPending,ValueError,OSError) as exc:
                self.log('player_repair_retry',target='B',attempt=attempt+1,reason=str(exc))
                continue
            finally:
                try:self.stop_audio()
                finally:
                    for name,value in saved.items():
                        if value is missing:self.__dict__.pop(name,None)
                        else:setattr(self,name,value)
            self.verify_recovery_identity()
            try:install_repair(folder,replay)
            except (OSError,ValueError) as exc:
                self.log('player_repair_retry',target='B',attempt=attempt+1,reason=str(exc))
                continue
            self.log('player_repair_validated',target='B',attempt=attempt+1,
                     retained_players=metadata['player_order'][:-1],folder=str(replay))
            return True
        return False

    def on_first_round_retry(self,attempt,reason):
        self.stop_audio()
        self.mouse.check_observation()
        archive=self.audio_folder/'recovery_attempts'/f'failed_{attempt}'
        archive.mkdir(parents=True,exist_ok=False)
        import shutil
        if (self.audio_folder/'session.json').exists():
            shutil.copy2(self.audio_folder/'session.json',archive/'session.json')
        # Preserve every failed capture with its own original time origin.
        # No old PCM/timeline is spliced into the new full round.
        for name in ('whole.wav','timeline.jsonl','capture_status.json','audio_error.log',
                     'STOP','clip_manifest.json','Input.wav','A.wav','B.wav',
                     'end_frame_confirmation.json','capture_end_frame.png','origin_page.png','origin_header_page.png',
                     'player_repair.json'):
            path=self.audio_folder/name
            if path.exists():path.replace(archive/name)
        (archive/'failure.json').write_text(json.dumps({'attempt':attempt,'reason':reason},
            ensure_ascii=False,indent=2),encoding='utf-8')
        self.audio_process=None
        self.audio_log=None
        self.last_capture_at=None
        self.capture_signal_warning=False
        self.comparison_record.update(recovery={'attempt':attempt,'reason':reason,'failed_capture':str(archive)})
        self.mouse.check_observation()
        self.start_audio()
        self.log('recovery_recording_ready',attempt=attempt,archive=str(archive))

    def prepare_pending_rationale(self):
        """Prepare real listening detail before analysis_done releases the form."""
        ready=getattr(self,'rationale_form_ready',None)
        if ready is None:return
        deadline=time.monotonic()+60
        while not ready.wait(.05):
            if self.event.is_set():return
            if time.monotonic()>=deadline:
                self.log('specific_rationale_unavailable',reason='form_prefetch_not_ready')
                return
        schema=(getattr(self,'rating_prefetch',None) or {}).get('screen',{}).get('form_schema') or {}
        if (schema.get('required_keys')!=['overall'] or not schema.get('rationale_required')
                or schema.get('basis')!='overall_preference_with_rationale'):return
        decisions=json.loads((self.audio_folder/'evaluation_decisions.json').read_text(encoding='utf-8'))
        winner=decisions['judgments'].get('naturalness',{}).get('judgment')
        if winner not in ('A','B'):return
        from audio_lab.original_rationale import load
        if load(self.audio_folder):return
        from preference_variety import recent_texts
        recent_path=self.audio_folder/'original_rationale_recent.json'
        write_json(recent_path,list(recent_texts(self)))
        from resource_limits import limited_command,worker_environment
        from model_process import wait_for_model
        command=[str(AUDIO/'.venv_gpu/Scripts/python.exe'),'-m','audio_lab.original_rationale',
                 str(self.audio_folder),winner,'--recent-file',str(recent_path)]
        self.status('模型分析中：正在比较本题实际停顿、重音和语气，同时准备简短理由。')
        status_path=self.audio_folder/'pipeline_status.json'
        if status_path.exists():
            status=json.loads(status_path.read_text(encoding='utf-8'))
            status['scoring_state_before_rationale']=status.get('state','draft_ready')
            status['state']='preparing_specific_rationale'
            status.pop('completed_at',None)
            write_json(status_path,status)
        with (self.audio_folder/'original_rationale.log').open('w',encoding='utf-8') as log:
            self.pipeline_process=subprocess.Popen(limited_command(command),cwd=ROOT,env=worker_environment(),
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            wait_for_model(self.pipeline_process,self.event,timeout=300)
        row=load(self.audio_folder)
        if row is None:raise RuntimeError('本题具体听感理由未生成；保留录音与评分，不使用自然度套话。')
        self.comparison_record.update(prepared_rationale={'text':row['text'],'winner':row['winner'],
            'source':'current_audio_observations','audio_sha256':row['audio_sha256']})
        self.log('specific_rationale_prepared',source='current_audio_observations',winner=row['winner'],previous_naturalness_vote=winner)
        status_path=self.audio_folder/'pipeline_status.json'
        if status_path.exists():
            status=json.loads(status_path.read_text(encoding='utf-8'))
            status['state']=status.pop('scoring_state_before_rationale',status.get('state','draft_ready'))
            status.update(completed_at=datetime.now().astimezone().isoformat(),
                rationale_source='current_complete_audio_observations',rationale_choice=row['winner'])
            if isinstance(getattr(self,'analysis_started_at',None),(int,float)):
                status['elapsed_seconds']=time.monotonic()-self.analysis_started_at
            write_json(status_path,status)

    def finish_audio_and_analyze(self):
        if getattr(self,'five_level_task',None):
            from reference_delivery import analyze
            return analyze(self)
        try:
            if self.event.is_set():return
            self.analysis_started_at=time.monotonic()
            self.log('analysis_started')
            self.stop_audio()
            log=(self.audio_folder/'pipeline.log').open('w',encoding='utf-8')
            try:
                command=[str(AUDIO/'.venv'/'Scripts'/'python.exe'),str(AUDIO/'pipeline.py'),str(self.audio_folder)]
                if getattr(self,'retry_failed_model_stages',False):command.append('--retry-failed')
                from resource_limits import limited_command,worker_environment
                self.pipeline_process=subprocess.Popen(limited_command(command),env=worker_environment(),
                    stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                from model_process import wait_for_model
                wait_for_model(self.pipeline_process,self.event)
            finally: log.close()
            self.prepare_pending_rationale()
        except Exception as exc:
            (self.audio_folder/'pipeline_status.json').write_text(json.dumps({'state':'needs_review','reason':str(exc)}),encoding='utf-8')
        finally:
            try:
                if self.event.is_set():return
                try:
                    status=json.loads((self.audio_folder/'pipeline_status.json').read_text(encoding='utf-8'))
                except (OSError,ValueError):
                    status={'state':'needs_review','reason':'分析进程未生成有效状态；请检查 pipeline.log'}
                if status.get('state') not in ('draft_ready','partial_ready','needs_review'):
                    status={'state':'needs_review','reason':'分析进程退出，未生成完整结果；请检查 pipeline.log'}
                    (self.audio_folder/'pipeline_status.json').write_text(json.dumps(status,ensure_ascii=False),encoding='utf-8')
                self.comparison_record.save_model(status,self.chain_finished_at,self.analysis_started_at)
                self.log('analysis_completed',state=status['state'],reason=status.get('reason',''))
                history={'mode':'new_question_only','matches':[],'reused_judgments':{}}
                if self.history_reuse_enabled:
                    from audio_lab.question_history import find_history
                    history=find_history(self.audio_folder)
                self.comparison_record.update(question_history=history)
                reused=history['reused_judgments']
                if reused:
                    model=self.comparison_record.data['model']
                    self.comparison_record.update(model={**model,'judgments':{
                        **model['judgments'],**{k:v for k,v in reused.items() if k in DIMENSIONS}}})
            finally:
                observer=getattr(self,'rating_observer',None)
                if observer:observer.stopped.set()
                self.analysis_done.set()

    def stop_audio(self):
        self.capture_active=False
        if self.audio_folder:
            (self.audio_folder/'FOLLOW_STOP').touch()
        follower=getattr(self,'follow_process',None)
        if follower and follower.poll() is None:
            try:follower.wait(timeout=2)
            except subprocess.TimeoutExpired:
                follower.terminate();follower.wait(timeout=5)
        follow_log=getattr(self,'follow_log',None)
        if follow_log and not follow_log.closed:follow_log.close()
        if self.audio_process and self.audio_process.poll() is None:
            (self.audio_folder/'STOP').touch()
            self.audio_process.wait(timeout=15)
        if self.audio_log and not self.audio_log.closed: self.audio_log.close()

    def run(self):
        try:
            self.prepare_audio_session()
            super().run()
        except Exception as exc:
            self.failure_reason=str(exc)
            raise
        finally:
            self.finished.set()
            if not self.round_captured:
                self.stop_audio()
                if self.audio_folder:
                    (self.audio_folder/'pipeline_status.json').write_text(json.dumps({
                        'state':'needs_review','reason':'首轮未完整完成，模型分析未启动：'+(self.failure_reason or '流程已取消'),
                        'analysis_seconds':0,'analysis_started':False},ensure_ascii=False,indent=2),encoding='utf-8')


class IntegratedApp(DynamicApp):
    defer_detector_loading=True

    def guard_ready(self):
        if not hasattr(self,'guard_run_id'):return True
        if getattr(self,'guard_update_in_progress',False):
            self.status.set('监护正在更新，请等待完成后再开始。');return False
        from fault_guard import guard_compatibility
        ready,message=guard_compatibility(ROOT)
        if not ready:self.status.set(message)
        return ready

    def start_task(self,action):
        # Test mode also runs real page automation. It must not bypass the
        # existing loaded-code check after an on-disk repair.
        from fault_guard import source_build,GUARD_BUILD
        if source_build(ROOT)!=GUARD_BUILD:
            self.status.set('助手代码已更新，当前窗口仍加载旧版。请关闭并重新打开助手，再点击“开始新一轮”。')
            return
        requested=getattr(self,'test_mode_var',None)
        self.run_test_mode=bool(requested is not None and requested.get())
        if self.run_test_mode:
            from uuid import uuid4
            self.guard_run_id='test_'+uuid4().hex
            self.guard_started=time.time();self.guard_stop_reason=''
            self.worker_watch=None
            self.manual_takeover_run=None;self.manual_takeover_runs=[]
            super().start_task(action)
            hotkey=getattr(self,'escape_hotkey',None)
            if hotkey:hotkey.arm(self.cancel)
            self.write_runtime_status(schedule=False)
            return
        if not self.guard_ready():return
        from stop_requests import pending
        from timer_handover import state as handover_state
        if any(handover_state(ROOT,item['run_id'])['state'] not in ('manual','confirmed','failed') for path,item in pending(ROOT)):
            self.status.set('上一轮有尚未处理的停止请求，完成计时核对后才能开始。');return
        if hasattr(self,'guard_run_id'):
            from fault_guard import read,ensure_guard
            guard=read(ROOT/'artifacts'/'fault_guard'/'status.json')
            self.last_guard_status=guard
            if guard.get('active') or guard.get('state')=='handling':
                self.status.set('监护进程正在处理上一轮的停止和远程计时，请完成后再开始。');return
            from uuid import uuid4
            run=uuid4().hex
            from timer_sentinel import arm
            try:
                self.timer_sentinel=arm(ROOT,run,{'pid':os.getpid(),
                    'process_created':self.guard_process_created},guard,getattr(self,'hwnd',None))
            except (OSError,RuntimeError) as exc:
                self.status.set(str(exc));return
            self.guard_run_id=run;self.guard_started=time.time();self.guard_stop_reason=''
            self.manual_takeover_run=None
            self.manual_takeover_runs=[]
            self.health_monitor.begin('run_'+self.guard_run_id,time.monotonic())
            from worker_watch import WorkerWatch
            self.worker_watch=WorkerWatch(self.guard_run_id)
            ensure_guard()
        super().start_task(action)
        hotkey=getattr(self,'escape_hotkey',None)
        if hotkey:hotkey.arm(self.cancel)
        if hasattr(self,'guard_run_id'):self.write_runtime_status(schedule=False)

    def check_escape(self):
        if self.escape_hotkey.pressed.is_set():
            self.escape_hotkey.pressed.clear()
            self.stop()
        self.root.after(25,self.check_escape)

    def close(self):
        self.stop_tasking_follow()
        if getattr(self,'guard_run_id',''):
            from timer_handover import state as handover_state
            preserve=bool(getattr(self,'manual_takeover_run',None) or
                          handover_state(ROOT,self.guard_run_id)['state']=='manual')
            self.stop(reason='用户关闭了助手窗口',keep_timer=preserve)
            self.write_runtime_status(schedule=False)
        hotkey=getattr(self,'escape_hotkey',None)
        if hotkey:hotkey.close()
        super().close()

    def stop(self,reason=None,keep_timer=False):
        arena_event=getattr(self,'arena_event',None)
        if arena_event is not None:
            arena_event.set()
            self.status.set('正在停止 A/B 试用。')
            return
        testing=getattr(self,'run_test_mode',False)
        if testing:keep_timer=True
        if not getattr(self,'cycle_pausing',False):self.stop_tasking_follow()
        if reason!='用户报告本题已人工处理，结束旧题操作并准备识别当前题':
            self.manual_handover_pending=False
        explicit_check=None
        if not keep_timer:
            self.manual_takeover_run=None
            self.manual_takeover_runs=[]
            if getattr(self,'guard_run_id',''):
                from timer_handover import state as handover_state
                if handover_state(ROOT,self.guard_run_id)['state']=='manual':
                    from uuid import uuid4
                    self.guard_run_id=uuid4().hex
                    explicit_check=self.guard_run_id
        if hasattr(self,'guard_run_id'):
            self.guard_stop_reason=reason or '用户按下 Esc 或停止按钮'
        publish_stop=False
        if getattr(self,'guard_run_id','') and not keep_timer:
            from fault_guard import read
            from timer_handover import state as handover_state
            existing=read(ROOT/'artifacts'/'timer_stop_status.json')
            decision=handover_state(ROOT,self.guard_run_id)
            preserve_result=(decision['state'] in ('busy','stopping','confirmed','failed') or
                existing.get('run_id')==self.guard_run_id and existing.get('state') in ('pending','stopping','confirmed','failed') or
                getattr(self,'stop_request_run',None)==self.guard_run_id)
            publish_stop=not preserve_result
            self.stop_request_run=self.guard_run_id
        super().stop()
        self.status.set('已请求停止答题；网页 Timer 尚未确认停止，请立即查看 Outlier。')
        if publish_stop:
            from compact_ui import show_health_alert
            show_health_alert(self,{'level':'error','title':'网页 Timer 尚未确认停止',
                'detail':'已请求停止答题，正在核对 Outlier。','action':'请立即查看网页 Timer；仅网站停止确认才算成功。'})
            self.root.bell();self.root.update_idletasks()
            # Show the warning BEFORE durable IO, cleanup and the guardian OCR.
            try:
                write_json(ROOT/'artifacts'/'timer_stop_status.json',{
                    'run_id':self.guard_run_id,'state':'pending','confirmed':False,
                    'reason':'已请求停止，网页 Timer 尚未确认停止，请立即查看 Outlier。'})
            except OSError:pass
        hotkey=getattr(self,'escape_hotkey',None)
        if hotkey:hotkey.disarm()
        flow=self.audio_workflow
        if flow is not None and getattr(flow,'stopped_at',None) is None:
            flow.stopped_at=time.monotonic()
        folder=getattr(flow,'audio_folder',None)
        if folder:
            for name in ('STOP','FOLLOW_STOP','STOP_ANALYSIS'):(folder/name).touch()
        for name in ('submit_monitor','rating_observer'):
            observer=getattr(flow,name,None)
            if observer is not None:observer.stopped.set()
        self.audio_status.set('已停止；本题资料已保留。')
        if hasattr(self,'guard_run_id'):self.write_runtime_status(schedule=False)
        if explicit_check or publish_stop:
            stop_check=explicit_check or self.guard_run_id
            from stop_requests import queue_stop
            queue_stop(ROOT,stop_check,getattr(flow,'hwnd',None) or getattr(self,'hwnd',None),
                       self.guard_stop_reason or '用户停止答题')
            # Also cover a very fast start/stop before the guardian was armed.
            write_json(ROOT/'artifacts'/'timer_check_request.json',{'id':stop_check,
                'run_id':stop_check,'hwnd':getattr(flow,'hwnd',None) or getattr(self,'hwnd',None)})
            if explicit_check:
                from fault_guard import ensure_guard
                ensure_guard()
        # Stop is pressed in this foreground Tk window. Hand focus back while
        # this process still owns it; a background watchdog cannot reliably
        # acquire it through SetForegroundWindow after Windows denies focus.
        hwnd=getattr(flow,'hwnd',None)
        from assistant import u
        if not keep_timer and getattr(self,'guard_run_id','') and isinstance(hwnd,int) and u.IsWindow(hwnd):
            u.ShowWindow(hwnd,9)
            u.SetForegroundWindow(hwnd)

        if testing:
            self.status.set('测试已暂停；录音和结果已保留。未切换 Outlier，未请求停止网页 Timer。')
            return
        if keep_timer:
            from timer_handover import takeover_message,state as handover_state
            self.status.set(takeover_message(handover_state(ROOT,self.guard_run_id)))
        elif not publish_stop and getattr(self,'guard_run_id',''):
            from timer_handover import takeover_message
            result=decision if decision['state']!='unclaimed' else existing
            self.status.set(takeover_message(result))

    def __init__(self):
        super().__init__()
        from escape_hotkey import EscapeHotkey
        self.escape_hotkey=EscapeHotkey()
        self.root.bind('<Escape>',lambda event:self.stop())
        self.root.after(25,self.check_escape)
        self.audio_workflow=None
        self.human_started_at=None
        self.model_seen=False
        self.human_fields={}
        self.notified_record=None
        self.replay_min.set('1');self.replay_max.set('2')
        self.short_enabled.set(True);self.scroll_after.set(True)
        from fault_guard import ProcessRef,ensure_guard
        process=ProcessRef(os.getpid());self.guard_process_created=process.created;process.close()
        self.guard_run_id='';self.guard_started=time.time();self.guard_stop_reason=''
        # Carry an unresolved timer across restarts instead of losing the warning.
        from fault_guard import read
        if not read(ROOT/'artifacts'/'timer_stop_status.json'):
            previous=read(ROOT/'artifacts'/'fault_guard'/'status.json').get('last_incident')
            incident=read(previous) if previous else {}
            if incident and not incident.get('timer',{}).get('confirmed'):
                write_json(ROOT/'artifacts'/'timer_stop_status.json',{
                    'run_id':incident.get('assistant',{}).get('run_id',''),
                    'state':'failed','confirmed':False,'reason':incident['timer'].get('reason','上次网页 Timer 未确认停止')})
        self.guard_status=tk.StringVar(value='远程停计时监护已启用；Telegram 尚待配置。')
        from compact_ui import build_dashboard
        build_dashboard(self)
        from health_monitor import HealthMonitor, interrupted_capture
        self.health_monitor=HealthMonitor()
        self.last_health_alert=None
        self.startup_health_alert=interrupted_capture(AUDIO/'sessions')
        self.root.after(500,self.check_audio)
        self.root.after(200,self.update_dashboard)
        self.root.after(500,self.write_runtime_status)
        ensure_guard()
        self.root.after(500,self.check_guard)

    def write_runtime_status(self,schedule=True):
        """Expose our own task state without needing desktop UI inspection."""
        try:
            flow=self.audio_workflow
            future=getattr(self,'task_future',None)
            record=getattr(flow,'comparison_record',None)
            analysis_started=getattr(flow,'analysis_started_at',None)
            analysis_done=getattr(flow,'analysis_done',None)
            analysis_active=analysis_started is not None and analysis_done is not None and not analysis_done.is_set()
            from fault_guard import GUARD_BUILD
            cycle=getattr(self,'cycle_observer',None)
            observed=getattr(cycle,'last_page',None) or {}
            payload={
                'build':GUARD_BUILD,'tasking_follow_phase':getattr(getattr(self,'cycle_gate',None),'phase',None)
                    if getattr(self,'cycle_observer',None) is not None else None,
                'tasking_follow_observation':{'kind':observed.get('kind'),
                    'age_seconds':time.monotonic()-observed['observed_at'] if observed.get('observed_at') else None,
                    'session_known':bool(observed.get('session')),'tab_timer':observed.get('tab_timer'),
                    'running_frames':getattr(getattr(self,'cycle_gate',None),'timing_count',0)} if cycle else None,
                'pid':os.getpid(),'updated_at':datetime.now().astimezone().isoformat(),
                'heartbeat_epoch':time.time(),'run_id':getattr(self,'guard_run_id',''),
                'test_mode':getattr(self,'run_test_mode',False),
                'task_failure':getattr(self,'task_failure',None),
                'conversation_startup':getattr(self,'conversation_startup_state',None),
                'answer_worker':self.worker_watch.snapshot() if getattr(self,'worker_watch',None) is not None else None,
                'process_created':getattr(self,'guard_process_created',None),
                'run_started_epoch':getattr(self,'guard_started',time.time()),
                'last_progress_epoch':time.time()-max(0,time.monotonic()-getattr(self.health_monitor,'progress_at',time.monotonic())),
                'analysis_active':analysis_active,
                'analysis_started_epoch':time.time()-max(0,time.monotonic()-analysis_started) if analysis_active else None,
                'repeated_fault_count':getattr(self.health_monitor,'failures',{}).get(getattr(self.health_monitor,'reason',''),0),
                'task_id':getattr(flow,'task_tracking',{}).get('task_id'),
                'question_sequence':getattr(self,'conversation_sequence',None) or getattr(flow,'task_tracking',{}).get('task_sequence'),
                'stop_reason':getattr(self,'guard_stop_reason','') or
                    (getattr(flow,'capture_validation_failure',None) or getattr(self.health_monitor,'reason','')
                     if self.cancel.is_set() else ''),
                'running':future is not None and not future.done(),
                'cancel_requested':self.cancel.is_set(),
                'escape_hotkey_registered':getattr(getattr(self,'escape_hotkey',None),'registered',False),
                'question_elapsed_display':self.question_duration.get(),
                'model_elapsed_display':self.model_duration.get(),
                'status':self.status.get(),'worker_status':getattr(flow,'worker_status',None),
                'target_hwnd':getattr(flow,'hwnd',None) or getattr(self,'hwnd',None),
                'session':str(getattr(flow,'directory','')),
                'recording':str(getattr(flow,'audio_folder','')),
                'progress':record.data.get('question_progress') if record else None,
                'submit_pending':getattr(flow,'remote_submitted',False) is True,
                'capture_pending':getattr(flow,'capture_repair_pending',False) is True,
                'review_pending':getattr(flow,'pending_review',False) is True}
            # Keep polling/UI responsiveness; coalesce only routine snapshots.
            # Explicit lifecycle publications (schedule=False) remain immediate.
            key=dict(payload)
            for name in ('updated_at','heartbeat_epoch','last_progress_epoch',
                         'analysis_started_epoch','question_elapsed_display','model_elapsed_display'):
                key.pop(name,None)
            key['analysis_started_monotonic']=analysis_started if analysis_active else None
            if isinstance(key.get('answer_worker'),dict):
                key['answer_worker']=dict(key['answer_worker'])
                key['answer_worker'].pop('checkpoint_epoch',None)
            if isinstance(key.get('tasking_follow_observation'),dict):
                key['tasking_follow_observation']=dict(key['tasking_follow_observation'])
                key['tasking_follow_observation'].pop('age_seconds',None)
                key['tasking_follow_observation'].pop('running_frames',None)
            now=time.monotonic()
            previous=getattr(self,'runtime_snapshot_written_at',None)
            if (schedule and previous is not None and now-previous<1.
                    and key==getattr(self,'runtime_snapshot_key',None)):
                return
            write_json(ROOT/'artifacts'/'assistant_runtime_status.json',payload)
            self.runtime_snapshot_written_at=now;self.runtime_snapshot_key=key
        except OSError:
            pass
        finally:
            if schedule:self.root.after(250,self.write_runtime_status)

    def show_guard_settings(self):
        from guard_ui import show_settings
        show_settings(self)

    def worker_exited(self,watch,event):
        if getattr(self,'run_test_mode',False):return
        from timer_handover import state as handover_state
        if handover_state(ROOT,watch.run_id)['state']=='manual':return
        from stop_requests import queue_stop
        flow=self.audio_workflow
        if handover_state(ROOT,watch.run_id)['state']=='unclaimed':
            write_json(ROOT/'artifacts/timer_stop_status.json',{'run_id':watch.run_id,
                'state':'pending','confirmed':False,'reason':'答题线程已退出，网页 Timer 尚未确认停止'})
        queue_stop(ROOT,watch.run_id,getattr(flow,'hwnd',None) or getattr(self,'hwnd',None),
                   getattr(flow,'remote_status',None) or '答题线程已退出，核对并停止远程计时')

    def manual_takeover(self,origin='manual_takeover_control'):
        if getattr(self,'run_test_mode',False):
            write_json(ROOT/'artifacts/last_stop_request.json',{
                'at':datetime.now().astimezone().isoformat(),'origin':origin,
                'run_id':getattr(self,'guard_run_id',''),'test_mode':True})
            self.stop(reason=('测试模式切页接管暂停' if origin=='tasking_page_transition'
                              else '测试模式接管按钮暂停'),keep_timer=True)
            return {'state':'manual','test_mode':True}
        # Cancellation must remain available when the primary guardian is dead
        # or outdated. Durable claims also fence the independent sentinel.
        stop_follow=getattr(self,'stop_tasking_follow',None)
        if callable(stop_follow) and not getattr(self,'cycle_pausing',False):stop_follow()
        from timer_handover import request_takeover,state as handover_state,begin_stop,finish_stop,takeover_message,combined_state
        from fault_guard import read
        from uuid import uuid4
        timer=read(ROOT/'artifacts'/'timer_stop_status.json')
        request=read(ROOT/'artifacts'/'timer_check_request.json')
        watch=read(ROOT/'artifacts'/'fault_guard'/'watch.json')
        guard=read(ROOT/'artifacts'/'fault_guard'/'status.json')
        run=getattr(self,'guard_run_id','') or (guard.get('active') or {}).get('run_id') or timer.get('run_id') or request.get('run_id') or uuid4().hex
        runs={run}
        from timer_sentinel import armed_runs
        for armed in armed_runs(ROOT):
            if handover_state(ROOT,armed)['state']!='confirmed':runs.add(armed)
        from stop_requests import pending
        for path,queued in pending(ROOT):
            if handover_state(ROOT,queued['run_id'])['state']!='confirmed':runs.add(queued['run_id'])
        for owner in (watch.get('active'),(watch.get('pending_incident') or {}).get('assistant'),guard.get('active')):
            if owner and owner.get('run_id'):runs.add(owner['run_id'])
        if request.get('id') and watch.get('last_check')!=request['id']:
            runs.add(request.get('run_id') or request['id'])
        # Older completed stops must not be described as "kept running".
        if (handover_state(ROOT,run)['state']=='unclaimed' and timer.get('run_id')==run
                and timer.get('state') in ('confirmed','failed','stopping')):
            if begin_stop(ROOT,run) and timer.get('state')!='stopping':finish_stop(ROOT,run,timer)
        for target in sorted(runs):request_takeover(ROOT,target)
        acknowledged=getattr(self,'acknowledged_timer_runs',set())
        runs={target for target in runs if target==run or not (
            target in acknowledged and handover_state(ROOT,target)['state'] in ('failed','confirmed'))}
        result=combined_state(ROOT,runs)
        self.guard_run_id=run
        self.manual_takeover_run=run
        self.manual_takeover_runs=sorted(runs)
        # Local cancellation only; never publish a fresh timer stop from takeover.
        self.stop(reason='用户人工接管，取消答题操作',keep_timer=True)
        self.manual_takeover_run=run
        self.status.set(takeover_message(result))
        from compact_ui import show_health_alert
        show_health_alert(self,{'level':'warning' if result['state']=='manual' else 'error',
            'title':'已人工接管' if result['state']=='manual' else '停 Timer 已经开始',
            'detail':takeover_message(result),'action':'等待答题后台退出后再操作网页。' if result['state']=='manual' else '请先核对计时结果，再继续答题。'})
        self.root.update_idletasks()
        return result

    def continue_round(self):
        """Resume the retained question only after local cancellation has settled."""
        from task_modes import route_selected_mode
        from task_modes import CONVERSATION
        mode=getattr(self,'task_mode',None)
        future=getattr(self,'task_future',None)
        if mode is not None and mode.get()==CONVERSATION and (future is None or future.done()):
            flow=getattr(self,'conversation_workflow',None)
            folder=getattr(flow,'folder',None)
            if isinstance(folder,(str,Path)):
                folder=Path(folder)
                if (folder/'conversation_review.json').exists() and all(
                        (folder/(name+'.wav')).exists() for name in ('A','B')):
                    self.conversation_resume_folder=folder
                elif any((folder/(name+'_playback.json')).exists() for name in ('A','B')):
                    self.conversation_capture_resume_folder=folder
        if route_selected_mode(self):return
        future=getattr(self,'task_future',None)
        flow=getattr(self,'audio_workflow',None)
        analysis=getattr(flow,'analysis_done',None)
        if ((future is not None and not future.done()) or
                analysis is not None and not analysis.is_set() and
                getattr(flow,'analysis_started_at',None) is not None):
            self.status.set('后台正在退出，请稍候再点继续本轮。');return
        if not flow or not getattr(flow,'audio_folder',None):
            self.status.set('本轮尚无保存的题目，请点击开始新一轮。');return
        # resume_remote verifies the saved identity before any answer is reused.
        self.resume_remote()

    def manual_complete_and_continue(self):
        if getattr(self,'manual_handover_pending',False):return
        flow=self.audio_workflow
        record=getattr(flow,'comparison_record',None)
        data=getattr(record,'data',{})
        previous=data.get('verified_question_marker') or data.get('question_marker') or getattr(flow,'question_marker',())
        if not dict(previous).get('prompt'):
            self.status.set('旧题号尚未确认；请先停止，再用“新一轮答题”识别当前页面。');return
        result=self.manual_takeover()
        if result['state']!='manual':return
        if record:
            record.update(manual_handover={'reported_at':datetime.now().astimezone().isoformat(),
                'state':'user_reported_complete','previous_marker':previous,
                'submission_confirmed':False})
        self.manual_handover_pending=True
        self.manual_previous_marker=previous
        self.root.after(200,self.finish_manual_handover)

    def finish_manual_handover(self):
        if not getattr(self,'manual_handover_pending',False):return
        future=getattr(self,'task_future',None)
        flow=self.audio_workflow
        analysis=getattr(flow,'analysis_done',None)
        if ((future is not None and not future.done()) or
                analysis is not None and not analysis.is_set() and getattr(flow,'analysis_started_at',None) is not None):
            self.root.after(200,self.finish_manual_handover);return
        from fault_guard import read
        guard=read(ROOT/'artifacts'/'fault_guard'/'status.json')
        if guard.get('state')=='handling' or guard.get('active'):
            self.root.after(200,self.finish_manual_handover);return
        self.manual_handover_pending=False
        if not self.timer_restart_allowed():
            self.status.set('旧题操作已结束；请先核对停止 Timer，再点“本题已人工处理”继续。');return
        self.required_previous_marker=self.manual_previous_marker
        self.manual_next_sequence=getattr(self.audio_workflow,'task_tracking',{}).get('task_sequence',1)+1
        self.audio_workflow=None
        self.run_integrated()

    def timer_restart_allowed(self):
        if getattr(self,'confirmed_round_start',False):
            from round_handover import fence_previous_rounds
            ready,_=fence_previous_rounds(ROOT,[getattr(self,'guard_run_id','')])
            if not ready:self.status.set('旧轮停止操作尚未退出；请等待结果并核对 Outlier，再确认开工。')
            return ready
        if not hasattr(self,'guard_run_id'):return True
        from fault_guard import read
        timer=read(ROOT/'artifacts'/'timer_stop_status.json')
        run=getattr(self,'guard_run_id','')
        takeover=getattr(self,'manual_takeover_run',None)
        if takeover:
            from timer_handover import combined_state,takeover_message
            result=combined_state(ROOT,getattr(self,'manual_takeover_runs',[]) or [takeover])
            if result['state'] in ('busy','stopping','failed'):
                self.status.set(takeover_message(result));return False
        blocked=timer.get('state') in ('pending','stopping','failed') and timer.get('confirmed') is not True
        if blocked:
            from timer_handover import combined_state
            if (getattr(self,'manual_takeover_run',None)==run and run
                    and combined_state(ROOT,getattr(self,'manual_takeover_runs',[]) or [run])['state']=='manual'):
                return True
            self.status.set('网页 Timer 尚未确认停止。请先在“故障通知与远程停计时”中核对并停止计时。')
        return not blocked

    def check_guard(self):
        if getattr(self,'run_test_mode',False):
            self.guard_status.set('测试模式：暂停和故障只停助手，不切换 Outlier，不操作网页 Timer。')
            self.root.after(100,self.check_guard)
            return
        from fault_guard import read,guard_compatibility
        from phone_notify import settings
        request=read(ROOT/'artifacts'/'guardian_stop_request.json')
        from timer_handover import state as handover_state
        takeover=getattr(self,'manual_takeover_run',None)
        manual=bool(takeover and handover_state(ROOT,takeover)['state']=='manual')
        if (not manual and request.get('run_id') and request.get('run_id')==self.guard_run_id and
                not self.cancel.is_set()):self.stop(reason=request['reason'])
        guard=read(ROOT/'artifacts'/'fault_guard'/'status.json')
        timer=read(ROOT/'artifacts'/'timer_stop_status.json')
        if timer.get('run_id'):
            from timer_handover import recover_interrupted
            recover_interrupted(ROOT,timer['run_id'])
            timer=read(ROOT/'artifacts'/'timer_stop_status.json')
        alarm_key=(timer.get('run_id'),timer.get('state'))
        if (timer.get('run_id')==self.guard_run_id and timer.get('state') in ('pending','failed')
                and alarm_key!=getattr(self,'timer_alarm_key',None)):
            self.root.bell()
        self.timer_alarm_key=alarm_key
        configured=settings().get('enabled',False)
        text='远程停计时监护已启用；'+('Telegram 已配置。' if configured else 'Telegram 尚待配对。')
        ready,version_message=guard_compatibility(ROOT)
        if ready:self.last_guard_status=guard
        else:self.supervise_guard(guard)
        if not ready:text=version_message
        if guard.get('state')=='handling':text='正在停止远程 Outlier 计时并准备通知。'
        elif guard.get('last_incident'):
            incident=read(guard['last_incident']);confirmed=incident.get('timer',{}).get('confirmed')
            text+=' 上次远程计时：'+('已确认停止。' if confirmed else '未确认停止，请查看。')
        notification=getattr(self,'guard_test_notification',None)
        if notification:
            receipt=read(ROOT/'artifacts'/'notification_outbox'/(notification+'.json'))
            text+=' 测试通知：'+('Telegram 已接收。' if receipt.get('state')=='sent' else '等待发送回执。')
        self.guard_status.set(text)
        self.root.after(100,self.check_guard)

    def supervise_guard(self,guard):
        from fault_guard import monitor_lost,launch_rescue
        from stop_requests import pending
        from timer_handover import state as handover_state
        run=getattr(self,'guard_run_id','')
        if not run:return
        known=guard if guard.get('pid') else getattr(self,'last_guard_status',{})
        if not monitor_lost(known):return
        future=getattr(self,'task_future',None)
        if future is not None and not future.done() and not self.cancel.is_set():
            self.stop(reason='独立监护失联，停止答题并请求计时保障')
        queued=any(item['run_id']==run for path,item in pending(ROOT))
        if queued and handover_state(ROOT,run)['state']=='unclaimed':
            launched=getattr(self,'rescue_runs',set())
            if run not in launched:
                launch_rescue(ROOT,run)
                self.rescue_runs=launched|{run}

    def update_dashboard(self):
        future=getattr(self,'task_future',None)
        busy=future is not None and not future.done()
        arena_running=getattr(self,'arena_event',None) is not None
        if busy and not self.cancel.is_set():
            from assistant import u
            if u.GetAsyncKeyState(0x1B)&0x8000:self.stop()
        running=busy and not self.cancel.is_set()
        flow=self.audio_workflow
        if hasattr(self,'activity_status'):self.activity_status.set(workflow_activity(running,flow))
        analysis=getattr(flow,'analysis_done',None)
        cleaning=bool(not running and (busy or analysis is not None and not analysis.is_set()
                     and getattr(flow,'analysis_started_at',None) is not None))
        if hasattr(self,'run_indicator'):
            self.run_indicator.set('运行中' if running or arena_running else '正在停止' if cleaning else '已停止' if future is not None else '待命')
        from task_modes import ARENA,CONVERSATION
        mode=getattr(self,'task_mode',None)
        arena=mode is not None and mode.get()==ARENA
        warming=(mode is not None and mode.get()==CONVERSATION and
                 getattr(self,'conversation_prewarm_state',None)=='warming')
        self.start_button.configure(state='disabled' if busy or cleaning or arena_running or warming else 'normal',
            text='评审中…' if arena_running else '自动答题中…' if running else '正在停止…' if cleaning else
                 '正在预热识别资源…' if warming else '开始评审' if arena else '开始新一轮')
        continue_button=getattr(self,'continue_button',None)
        if continue_button:
            from task_modes import CONVERSATION
            conversation_test=(getattr(self,'run_test_mode',False)
                and getattr(self,'task_mode',None) is not None and self.task_mode.get()==CONVERSATION)
            continue_button.configure(state='normal' if not busy and not cleaning and
                (getattr(flow,'audio_folder',None) or conversation_test) else 'disabled')
        confirmed_button=getattr(self,'confirmed_start_button',None)
        if confirmed_button:confirmed_button.configure(state='disabled' if busy or cleaning else 'normal')
        # Cancellation remains accessible after a worker error and during cleanup.
        self.stop_button.configure(state='normal')
        if flow is not None and not running and getattr(flow,'stopped_at',None) is None:
            flow.stopped_at=time.monotonic()
        conversation=type(getattr(self,'conversation_sequence',None)) is int
        if conversation:
            started=self.conversation_started
            if running or getattr(self,'conversation_finished_start',None)!=started:
                self.question_duration.set(f'{max(0,int(time.monotonic()-started))} 秒')
            if not running:
                self.conversation_finished_start=started
                if self.conversation_phase=='analysis':self.model_duration.set('分析已停止')
                if self.conversation_phase=='next_question_confirmed' and hasattr(self,'run_indicator'):
                    self.run_indicator.set('已完成')
        record=None if conversation else getattr(flow,'comparison_record',None)
        if record:
            progress=record.data.get('question_progress',{})
            sequence=getattr(flow,'task_tracking',{}).get('task_sequence',1)
            phase=('录音核验未通过 · 等待恢复' if getattr(flow,'capture_repair_pending',False) is True
                   else progress.get('label','识别当前题'))
            if (phase=='首轮录音' and getattr(flow,'current_player',None)
                    and not getattr(flow,'round_captured',False)):
                phase+=' · 正在播放 '+flow.current_player
            self.question_stage.set(f'本轮第 {sequence} 题 · '+(phase if running else
                '正在停止后台任务' if cleaning else '已停止'))
            timings=record.data.get('timings',{})
            total=timings.get('total_until_submit_seconds')
            if total is None:total=max(0,(getattr(flow,'stopped_at',None) or time.monotonic())-getattr(flow,'task_started_monotonic',record.started))
            submitted=' · 已确认下一题' if progress.get('phase')=='page_changed' else ' · 等待提交结果'
            if getattr(flow,'justification_review_reason',''):submitted=' · 理由待复核，尚未确认提交'
            self.question_duration.set(f'{total:.1f} 秒'+(submitted if 'total_until_submit_seconds' in timings else ''))
            model=record.data.get('model')
            if not model and getattr(flow,'capture_repair_pending',False) and hasattr(self,'rationale_preview'):
                self.rationale_preview.set('本题模型尚未启动：录音完整性核验未通过。'+str(getattr(flow,'capture_validation_failure','') or '请恢复本题录音。'))
            if model:
                self.model_duration.set(f'{model.get("elapsed_seconds",0):.1f} 秒')
            elif not running:self.model_duration.set('已停止 · 未完成评价')
            elif getattr(flow,'analysis_started_at',None) is not None:
                self.model_duration.set(f'{time.monotonic()-flow.analysis_started_at:.1f} 秒 · 生成中')
                if hasattr(self,'rationale_preview'):
                    prepared=record.data.get('prepared_rationale',{})
                    self.rationale_preview.set('本题 rationale（已准备）：'+prepared['text'] if prepared.get('text') else
                        '本题 rationale：正在分析本题听感并准备理由。')
            elif getattr(flow,'capture_repair_pending',False):self.model_duration.set('录音核验未通过')
            else:self.model_duration.set('首轮录音中' if getattr(flow,'audio_zero',None) is not None else '准备播放')
        if flow is not None and not running and not cleaning and not getattr(self,'task_failure',None):
            from fault_guard import read
            timer=read(ROOT/'artifacts'/'timer_stop_status.json')
            confirmed=timer.get('run_id')==getattr(self,'guard_run_id','') and timer.get('confirmed') is True
            testing=bool(getattr(self,'run_test_mode',False))
            reason=(getattr(self,'guard_stop_reason','') or
                    getattr(flow,'capture_validation_failure','') or
                    getattr(getattr(self,'health_monitor',None),'reason',''))
            stopped_signature=(getattr(self,'guard_run_id',''),confirmed,testing,reason)
            if getattr(self,'stopped_message_signature',None)!=stopped_signature:
                self.stopped_message_signature=stopped_signature
                timer_message=('测试模式未请求停止网页 Timer。' if testing else
                    '网页 Timer 已确认停止。' if confirmed else '网页 Timer 未确认停止，请立即查看 Outlier。')
                self.status.set('已停止答题；'+(reason+' ' if reason else '')+timer_message+'本题资料已保留。')
            self.audio_status.set('已停止；新一轮请点击上方开始按钮。')
        if getattr(self,'task_failure',None):
            from compact_ui import show_task_error
            show_task_error(self,self.task_failure)
        takeover=getattr(self,'manual_takeover_run',None)
        if takeover:
            from timer_handover import combined_state,takeover_message
            result=combined_state(ROOT,getattr(self,'manual_takeover_runs',[]) or [takeover])
            takeover_signature=(takeover,result['state'],cleaning)
            if getattr(self,'takeover_message_signature',None)!=takeover_signature:
                self.takeover_message_signature=takeover_signature
                self.status.set(takeover_message(result)+(' 正在结束答题后台，请稍候。' if cleaning else ' 答题鼠标操作已停止，可以继续本轮。'))
        self.update_health_alert(running,flow)
        self.root.after(200,self.update_dashboard)

    def handle_health_event(self,payload):
        current=getattr(self.audio_workflow,'task_tracking',{}).get('task_id')
        if current and payload['data'].get('task_id')!=current:return
        self.health_monitor.observe(payload['event'],payload['data'],payload['at'])

    def update_health_alert(self,running,flow):
        from compact_ui import show_health_alert
        if getattr(self,'run_test_mode',False):
            show_health_alert(self,None)
            return
        now=time.monotonic()
        from fault_guard import read
        reason=getattr(flow,'justification_review_reason','')
        if running and reason:
            show_health_alert(self,{'level':'warning','title':'理由未填写 · 等待复核',
                'detail':reason,'action':'弹窗尚未确认提交。请暂停后复核 A/B 与理由；保留录音和选项。'})
            return
        takeover=getattr(self,'manual_takeover_run',None)
        if takeover:
            from timer_handover import combined_state,takeover_message
            result=combined_state(ROOT,getattr(self,'manual_takeover_runs',[]) or [takeover])
            show_health_alert(self,{'level':'warning' if result['state']=='manual' else 'error',
                'title':'已人工接管' if result['state']=='manual' else 'Timer 已确认停止' if result['state']=='confirmed' else '停 Timer 已经开始或结果未确认',
                'detail':takeover_message(result),'action':'处理完当前题后点击“本题已人工处理”。' if result['state']=='manual' else '恢复计时后再点击新一轮答题。'})
            return
        timer=read(ROOT/'artifacts'/'timer_stop_status.json')
        if (not running and timer.get('state') in ('pending','stopping','failed')
                and timer.get('confirmed') is not True):
            answer_reason=(getattr(flow,'capture_validation_failure',None) or
                           getattr(self.health_monitor,'reason','') or getattr(self,'guard_stop_reason',''))
            detail=timer.get('reason','停止操作尚未取得网站确认。')
            if answer_reason:detail='答题停止原因：'+answer_reason+'\n计时状态：'+detail
            show_health_alert(self,{'level':'error','title':'网页 Timer 尚未确认停止',
                'detail':detail,
                'action':'请立即查看 Outlier；助手停止不代表网页 Timer 已停。'})
            return
        task=getattr(flow,'task_tracking',{}).get('task_id')
        if task:self.health_monitor.begin(task,now)
        folder=getattr(flow,'audio_folder',None)
        note=' 本题资料保存在本机。' if folder else ''
        analysis_started=getattr(flow,'analysis_started_at',None)
        done=getattr(flow,'analysis_done',None)
        if done is None or done.is_set():analysis_started=None
        alert=self.health_monitor.snapshot(now,running,self.status.get(),
            capture_pending=getattr(flow,'capture_repair_pending',False) is True,
            review_pending=getattr(flow,'pending_review',False) is True,record_note=note,
            analysis_started=analysis_started)
        if running:self.startup_health_alert=None
        if not flow and not alert:alert=self.startup_health_alert
        show_health_alert(self,alert)
        # Persist changes in fault kind, not the per-second countdown.
        signature=(alert['level'],alert['detail']) if alert else None
        if signature!=self.last_health_alert:
            self.last_health_alert=signature
            try:
                (ROOT/'artifacts').mkdir(exist_ok=True)
                with (ROOT/'artifacts'/'health_alerts.jsonl').open('a',encoding='utf-8') as output:
                    output.write(json.dumps({'time':datetime.now().astimezone().isoformat(),
                        'task_id':task,'alert':alert},ensure_ascii=False)+'\n')
            except OSError:
                pass  # A failed diagnostic log must not stop UI updates.

    def refresh_task_labels(self):
        first='A' if self.task_type.get().startswith('仅') else 'Input'
        order='A/B' if first=='A' else 'Input/A/B'
        def visit(parent):
            for widget in parent.winfo_children():
                if isinstance(widget,ttk.LabelFrame) and str(widget.cget('text')).startswith('联合模式：'):
                    widget.configure(text=f'联合模式：首轮完整 {order}；最多补听两次＋有限短听；结果就绪后代选评价')
                if isinstance(widget,ttk.Label):
                    text=str(widget.cget('text'))
                    if text.startswith('首轮 B 结束后，重播'):
                        widget.configure(text=f'首轮 B 结束后，重播 {first} 的停顿（秒）：')
                    elif text.startswith('重听次数包含第一遍'):
                        widget.configure(text=f'补听第一遍 {first}；后续随机 A/B；按实际计时与图标确认。')
                visit(widget)
        visit(self.root)

    def start_human_timer(self):
        self.human_started_at=time.monotonic()
        self.human_status.set('计时中。请直接在远程网页选择或修改，助手自动记录，理由默认留空。')

    def show_transcripts(self):
        flow=self.audio_workflow
        if not flow or not flow.audio_folder:
            self.audio_status.set('请先启动本题联合流程，或载入已保存题目的结果。'); return
        from tkinter.scrolledtext import ScrolledText
        from audio_lab.transcript_report import transcript_report
        window=tk.Toplevel(self.root)
        window.title('本题转写与耗时 · '+flow.audio_folder.name)
        text=ScrolledText(window,width=100,height=24,wrap='word')
        text.pack(fill='both',expand=True,padx=8,pady=8)
        text.insert('1.0',transcript_report(flow.audio_folder))
        text.configure(state='disabled')

    def load_saved_result(self):
        current=self.audio_workflow
        if current and (not current.finished.is_set() or
                current.round_captured and not current.analysis_done.is_set()):
            self.audio_status.set('当前题目仍在运行，请等待结束再查看旧题。'); return
        folder=filedialog.askdirectory(title='选择 integrated_session 开头的题目目录',initialdir=str(AUDIO/'sessions'))
        if not folder: return
        observer=getattr(current,'rating_observer',None)
        if observer: observer.stopped.set()
        try:
            record=ComparisonRecord.load(folder,AUDIO/'sessions'/'feedback_library.jsonl')
            status=json.loads((Path(folder)/'pipeline_status.json').read_text(encoding='utf-8'))
            if status['state'] not in ('draft_ready','partial_ready','needs_review'):
                raise ValueError('此题仍在分析，请稍后再查看。')
            elapsed=status.get('elapsed_seconds',0)
            status.setdefault('completed_at',datetime.fromtimestamp((Path(folder)/'pipeline_status.json').stat().st_mtime).astimezone().isoformat())
            first_finished=record.started+record.data.get('timings',{}).get('first_round_seconds',0)
            metadata=json.loads((Path(folder)/'session.json').read_text(encoding='utf-8'))
            variant=metadata.get('question_variant')
            if variant:
                from reference_delivery import load_result
                result=load_result(folder)
                record.update(reference_delivery=result,model={'state':'draft_ready','elapsed_seconds':elapsed,
                    'judgments':{variant:{'judgment':result['choice'],'reason':result['rationale']}}})
            else:
                record.save_model(status,first_finished,time.monotonic()-elapsed,recovered=True)
            done=threading.Event(); done.set()
            self.audio_workflow=SimpleNamespace(audio_folder=Path(folder),comparison_record=record,
                finished=done,analysis_done=done,round_captured=True,analysis_started_at=None)
            self.task_type.set(('五档听评（已保存题目）：'+variant) if variant else
                '仅 A＋B（已保存题目）' if record.data['model']['judgments']['speaker']['judgment']=='不适用' else 'Input＋A＋B（已保存题目）')
            self.refresh_task_labels()
            self.model_seen=True
            self.human_started_at=time.monotonic()
            for key,(answer,reason) in self.human_fields.items():
                item=(record.data.get('human') or {}).get('judgments',{}).get(key,{})
                answer.set(item.get('judgment','')); reason.set(item.get('reason',''))
            self.human_status.set('已载入保存的题目，可查看模型结果或修改自己的判断。')
        except Exception as exc:
            self.audio_status.set('无法载入：'+str(exc))

    def save_human(self):
        flow=self.audio_workflow
        if getattr(flow,'five_level_task',None) or (flow and flow.comparison_record and flow.comparison_record.data.get('reference_delivery')):
            self.human_status.set('五档题请在网页按实际五档修改；旧五维评分栏不用于本题。')
            return
        if not flow or not flow.comparison_record or self.human_started_at is None:
            self.human_status.set('请先启动本题联合流程。'); return
        try:
            flow.comparison_record.save_human({key:{'judgment':fields[0].get(),'reason':fields[1].get()}
                for key,fields in self.human_fields.items()},self.human_started_at,self.model_seen)
            self.human_status.set('已保存：以你的判断为准；每次修改均留历史。'+str(flow.audio_folder/'comparison.json'))
        except Exception as exc:
            self.human_status.set(str(exc))

    def resume_remote(self,folder=None):
        from task_modes import route_selected_mode
        if route_selected_mode(self):return
        if not self.guard_ready():return
        if not IntegratedApp.timer_restart_allowed(self):return
        future=getattr(self,'task_future',None)
        if future is not None and not future.done():
            self.status.set('后台任务尚未结束，请等待“正在停止”结束后再继续。');return
        current=self.audio_workflow
        folder=Path(folder) if folder else getattr(current,'audio_folder',None)
        if folder is None:
            self.status.set('请先查看已保存题目的结果，再继续记录本题。');return
        if current and not current.finished.is_set():
            self.status.set('本题仍在运行，请等待结束。');return
        previous=getattr(current,'rating_observer',None)
        if previous: previous.stopped.set()
        try:
            record=ComparisonRecord.load(folder,AUDIO/'sessions'/'feedback_library.jsonl')
            metadata=json.loads((folder/'session.json').read_text(encoding='utf-8'))
            context=json.loads((folder/'task_context.json').read_text(encoding='utf-8'))
            from question_progress import retained_capture_available
            has_model=bool(record.data.get('model'))
            if not has_model and not retained_capture_available(folder):
                raise ValueError('此题尚无可恢复的模型记录或已保存录音。')
            hwnd=self.select_window();self.activate(hwnd)
        except Exception as exc:
            self.status.set('无法继续记录：'+str(exc));return
        (folder/'STOP_ANALYSIS').unlink(missing_ok=True)
        def work(event,send):
            import re
            from audio_lab.task_context import capture_context
            from rating_reader import question_marker,marker_matches
            from continuous_runner import ContinuousRunner
            from assistant import u
            if self.detector is None:
                from vision import Detector
                self.detector=Detector()
            if not dict(metadata.get('question_marker',())).get('prompt'):
                original=cv2.imread(str(folder/'page.png'))
                if original is not None:
                    restored=self.detector.read_question_marker(original)
                    if dict(restored).get('prompt'):
                        metadata['question_marker']=restored
                        record.update(question_marker=restored)
            self.activate(hwnd)
            if event.wait(.6):return
            flow=RecordedWorkflow(hwnd,self.detector,event,send,grab,
                Settings(player_order=tuple(metadata['player_order']),auto_mode=True),ROOT)
            flow.round_captured=has_model
            if has_model:flow.analysis_done.set()
            flow.capture_repair_pending=not has_model
            flow.audio_folder=folder;flow.comparison_record=record
            flow.five_level_task=metadata.get('question_variant')
            from question_progress import QuestionProgress
            from submit_monitor import ManualSubmitMonitor
            flow.question_progress=QuestionProgress(record)
            flow.submit_monitor=ManualSubmitMonitor(flow)
            flow.submit_monitor.thread.start()
            flow.chain_finished_at=record.started+record.data.get('timings',{}).get('first_round_seconds',0)
            flow.mode_detected=True
            flow.question_marker=tuple(tuple(item) for item in record.data.get('verified_question_marker') or metadata.get('question_marker',[]))
            flow.recovery_identity={'marker':flow.question_marker}
            flow.task_tracking=record.data.get('task_tracking',{})
            flow.task_started_monotonic=record.started
            if flow.task_tracking.get('question_started_at'):
                began=datetime.fromisoformat(flow.task_tracking['question_started_at'])
                flow.task_started_monotonic=time.monotonic()-(datetime.now().astimezone()-began).total_seconds()
            observation=record.data.get('submission_observation',{})
            flow.remote_submitted=flow.question_progress.data['phase']=='submit_pending' or bool(
                observation.get('clicked_at') and observation.get('result')!='incomplete_form')
            self.audio_workflow=flow
            if not has_model:flow.log('retained_capture_resume',recording_preserved=True)
            def factory():
                next_flow=RecordedWorkflow(hwnd,self.detector,event,send,grab,
                    Settings(replay_min=1,replay_max=2,short_enabled=True,auto_mode=True),ROOT)
                self.audio_workflow=next_flow
                return next_flow
            def ready():
                try:grab(hwnd)
                except Exception:return False
                return True
            ContinuousRunner(event,send,factory,ready,lambda:bool(u.GetAsyncKeyState(0x1B)&0x8000),
                max_questions=getattr(self,'question_limit',None)).run(
                initial_flow=flow)
        self.start_task(work)

    def check_audio(self):
        if self.cancel.is_set():
            self.root.after(500,self.check_audio)
            return
        flow=self.audio_workflow
        if flow and getattr(flow,'mode_detected',False):
            label='仅 A＋B（自动识别，无参考音频）' if len(flow.settings.player_order)==2 else 'Input＋A＋B（自动识别，有参考音频）'
            if self.task_type.get()!=label:
                self.task_type.set(label)
                self.refresh_task_labels()
        if flow and flow.audio_folder:
            self.result_context.set('结果所属录音：'+flow.audio_folder.name+'；提交后等待自动刷新并继续下一题。')
            self.model_seen=True
            path=flow.audio_folder/'pipeline_status.json'
            # Show each model's evidence as soon as its file is available.
            try:
                comparison=json.loads((flow.audio_folder/'model_comparison.json').read_text(encoding='utf-8'))
                quality=comparison.get('quality',{})
                speaker=comparison.get('speaker_similarity',{})
                if all(n in quality for n in ('A','B')):
                    self.rating_table.item('quality',values=('音质',f'SigMOS A={quality["A"]["MOS_OVRL"]:.2f} / B={quality["B"]["MOS_OVRL"]:.2f}；需核对明显缺陷，不直接按分差选项'))
                if all(n in speaker for n in ('A','B')):
                    self.rating_table.item('speaker',values=('音色相似度',f'相似度 A={speaker["A"]:.3f} / B={speaker["B"]:.3f}；待核对'))
                if all(n in comparison.get('transcripts',{}) for n in ('A','B')):
                    self.rating_table.item('pronunciation',values=('发音忠实度','A/B转写已生成；目标正文待核对，不自动认定 Both Good'))
            except (OSError,ValueError,KeyError): pass
            try:
                scores=json.loads((flow.audio_folder/'naturalness.json').read_text(encoding='utf-8'))['scores']
                available=' / '.join(f'{n}={scores[n]["mos"]:.2f}' for n in ('A','B') if n in scores)
                if available: self.rating_table.item('naturalness',values=('自然度','UTMOSv2 '+available+'；待听感验证'))
            except (OSError,ValueError,KeyError): pass
            try:
                data=json.loads(path.read_text(encoding='utf-8'))
                labels={'preparing_specific_rationale':'正在比较本题完整 A/B 听感并准备具体理由','segmenting':'正在切分本题录音','analyzing_quality_speaker_asr':'正在分析内容、音质、音色',
                        'analyzing_asr':'正在本地转写（PyTorch · 英语）','analyzing_quality':'正在分析音质','analyzing_speaker':'正在分析音色',
                        'analyzing_naturalness':'正在分析自然度','analyzing_parallel':'正在并行分析内容、自然度与音质',
                        'analyzing_sequential':'正在依次分析内容、自然度与音质（低负载）',
                        'draft_ready':'模型结果已生成，等待核对',
                        'partial_ready':'部分结果已生成，失败维度需复核','needs_review':'需要复核'}
                self.audio_status.set(labels.get(data['state'],data['state'])+'；'+data.get('reason',str(flow.audio_folder)))
                if data['state'] not in ('needs_review','draft_ready','partial_ready'):
                    elapsed=0 if flow.analysis_started_at is None else time.monotonic()-flow.analysis_started_at
                    self.audio_status.set(labels.get(data['state'],data['state'])+f'；分析已用 {elapsed:.1f} 秒；最多补听两次。')
                if data['state']=='needs_review':
                    for key in self.rating_table.get_children():
                        title=self.rating_table.item(key,'values')[0]
                        self.rating_table.item(key,values=(title,'未生成：'+data.get('reason','需要复核录音或模型日志')))
                if data['state']=='draft_ready':
                    comparison=json.loads((flow.audio_folder/'model_comparison.json').read_text(encoding='utf-8'))
                    natural=json.loads((flow.audio_folder/'naturalness.json').read_text(encoding='utf-8'))
                    speaker=comparison['speaker_similarity']
                    scores=natural['scores']
                    quality=comparison['quality']
                    values={
                        'quality':f'SigMOS A={quality["A"]["MOS_OVRL"]:.2f} / B={quality["B"]["MOS_OVRL"]:.2f}；需核对明显缺陷，分差不直接决定选项',
                        'speaker':f'相似度 A={speaker["A"]:.3f} / B={speaker["B"]:.3f}；候选倾向 '+('A' if speaker['A']>speaker['B'] else 'B' if speaker['B']>speaker['A'] else '无差异')+'，未校准',
                        'pronunciation':'转写已保存；目标正文截图待核对，暂不判断 Both Good 或 A/B',
                        'naturalness':f'UTMOSv2 A={scores["A"]["mos"]:.2f} / B={scores["B"]["mos"]:.2f}；候选倾向 '+('A' if scores['A']['mos']>scores['B']['mos'] else 'B' if scores['B']['mos']>scores['A']['mos'] else '无差异')+'，待听感验证',
                        'overall':'待核对各维度与严重缺陷；尚未自动决定整体偏好或主要因素'}
                    for key,value in values.items():
                        title=self.rating_table.item(key,'values')[0]
                        self.rating_table.item(key,values=(title,value))
                    self.audio_status.set(f'本题模型证据已生成；分析共 {data.get("elapsed_seconds",0):.1f} 秒；请核对下表。目录：'+str(flow.audio_folder))
            except (OSError,ValueError,KeyError):
                self.audio_status.set('联合录音目录：'+str(flow.audio_folder))
            if not path.exists():
                try:
                    capture=json.loads((flow.audio_folder/'capture_status.json').read_text(encoding='utf-8'))
                    state=capture['state']
                    text=('正在定位题目和播放器，尚未开始录音或点击播放。' if state=='preparing' else
                          f'首轮录音：{capture.get("seconds",0):.1f} 秒；'+('正在录音，首轮完成后自动分析' if state=='recording' else state))
                    if getattr(flow,'capture_signal_warning',False):text+='；警告：画面播放中，录音尚未收到声音。'
                    self.audio_status.set(text)
                except (OSError,ValueError): pass
            if flow.analysis_started_at is not None and not flow.analysis_done.is_set() and not path.exists():
                self.audio_status.set(f'首轮已结束，正在保存录音并启动分析；已用 {time.monotonic()-flow.analysis_started_at:.1f} 秒。')
            record=flow.comparison_record
            if record and record.data['model']:
                model=record.data['model']
                from compact_ui import show_legacy_model_summary
                show_legacy_model_summary(self,record.data,flow.audio_folder)
                for key,item in model['judgments'].items():
                    if key in ('reference_delivery_match','naturalness_five_level','scene_fit_five_level') and not self.rating_table.exists(key):
                        self.rating_table.insert('', 'end', iid=key, values=(
                            {'naturalness_five_level':'自然度五档','scene_fit_five_level':'场景语气适配',
                             'reference_delivery_match':'参考表达还原'}[key],''))
                    title=self.rating_table.item(key,'values')[0]
                    human=record.data['human']
                    comparison=''
                    if human and human.get('judgments',{}).get(key,{}).get('judgment','需复核')!='需复核':
                        choice=human['judgments'][key]['judgment']
                        comparison=f'；你选 {choice}（'+('一致' if choice==item['judgment'] else '以你为准')+'）'
                    elif record.data.get('remote_ratings',{}).get(key,{}).get('source')=='model_auto':
                        choice=record.data['remote_ratings'][key]['judgment']
                        comparison=f'；网页已代选 {choice}，待你复核'
                    self.rating_table.item(key,values=(title,f'模型：{item["judgment"]}{comparison}；{item["reason"]}'))
                outcome={'draft_ready':'模型结果已出','partial_ready':'部分模型结果已出；失败项需复核'}.get(model['state'],'分析结束，需要复核')
                timing=record.data.get('timings',{})
                elapsed_parts=[outcome,f'分析共 {model["elapsed_seconds"]:.1f} 秒']
                if 'model_ready_since_session_seconds' in timing:
                    elapsed_parts.append(f'本题开始后第 {timing["model_ready_since_session_seconds"]:.1f} 秒完成')
                if 'first_round_to_model_seconds' in timing:
                    elapsed_parts.append(f'从首轮结束到结果 {timing["first_round_to_model_seconds"]:.1f} 秒')
                self.audio_status.set('；'.join(elapsed_parts)+'。后续补听已取消。')
                if self.notified_record is not record:
                    self.notified_record=record
            if getattr(flow,'remote_status',None): self.human_status.set(flow.remote_status)
            if record:
                timing=record.data.get('timings',{})
                elapsed=timing.get('total_until_submit_seconds')
                if elapsed is not None:
                    model_seconds=(record.data.get('model') or {}).get('elapsed_seconds')
                    self.result_context.set(f'本题提交总耗时 {elapsed:.1f} 秒；模型生成评价耗时 '+
                        (f'{model_seconds:.1f} 秒' if isinstance(model_seconds,(int,float)) else '尚无有效记录'))
        self.root.after(500,self.check_audio)

    def toggle_tasking_follow(self):
        self.status.set('自动跟随设置已更新；请在工具中点击准备自动跟随。')
        if not self.follow_tasking.get():self.stop_tasking_follow()

    def stop_tasking_follow(self):
        observer=getattr(self,'cycle_observer',None)
        if observer:observer.close()
        self.cycle_observer=None

    def warn_tasking_follow(self,message):
        self.status.set(message+'；答题未开始，网页 Timer 可能仍在运行，请立即核对 Outlier。')
        self.root.bell()
        from compact_ui import show_health_alert
        show_health_alert(self,{'level':'error','title':'开工联动未确认',
            'detail':message,'action':'请立即核对 Outlier；不要把未开始答题当作 Timer 已停止。'})

    def prepare_tasking_follow(self):
        from task_modes import route_selected_mode
        if route_selected_mode(self):return
        if not self.guard_ready():return
        future=getattr(self,'task_future',None)
        if future is not None and not future.done():
            self.status.set('本轮答题已在运行；先停止后再准备联动。');return
        try:hwnd=self.select_window()
        except Exception as exc:self.status.set(str(exc));return
        from tasking_cycle import CycleGate,CycleObserver
        import queue
        self.stop_tasking_follow()
        self.cycle_events=queue.Queue(maxsize=1);self.cycle_gate=CycleGate()
        self.cycle_target=hwnd;self.cycle_resume_folder=None;self.cycle_resume_marker=()
        observer=CycleObserver(hwnd,self.cycle_events);self.cycle_observer=observer
        observer.start()
        self.status.set('已准备，不开始识别或点击。请完成 Continue Tasking、共享选择和 Start Timer；在 Outlier 保持片刻供核对，再回 TTS 页面自动开始。')
        self.root.after(100,lambda:self.poll_tasking_follow(observer))

    def poll_tasking_follow(self,observer):
        if observer is not getattr(self,'cycle_observer',None):return
        import queue
        future=getattr(self,'task_future',None)
        gate=self.cycle_gate
        if gate.phase=='running' and (self.cancel.is_set() or future is None or future.done()):
            self.stop_tasking_follow();return
        if time.monotonic()-observer.heartbeat>25:
            self.stop_tasking_follow()
            if future is not None and not future.done():self.stop(reason='开工/停工观察线程失联')
            else:self.warn_tasking_follow('开工/停工观察失联，请重新准备')
            return
        try:
            while True:
                kind,page=self.cycle_events.get_nowait()
                if kind=='error':
                    self.stop_tasking_follow()
                    if future is not None and not future.done():self.stop(reason=page)
                    else:self.warn_tasking_follow(page)
                    return
                action=gate.observe(page)
                if not action and gate.phase=='waiting':
                    if page['kind']=='timing':
                        self.status.set('已确认 Timer 运行；请回到 TTS 页面，观察到标签计时增长后自动开始。'
                            if gate.evidence_at is not None else '已看到 Timer 运行，请保持页面片刻供连续确认。')
                    elif page['kind']=='task':
                        from tasking_cycle import RUNNING_EVIDENCE_MAX_AGE
                        self.status.set('已回到 TTS，正在核对 Outlier 标签计时是否增长。'
                            if gate.evidence_at is not None and time.monotonic()-gate.evidence_at<=RUNNING_EVIDENCE_MAX_AGE else
                            '等待开工：请先完成共享和 Start Timer，并在 Outlier 保持片刻供核对，再回 TTS。')
                if action=='pause':
                    # Fence old Timer requests BEFORE cancelling the answer
                    # worker. Its finally callback must see manual ownership.
                    self.cycle_pausing=True
                    try:result=self.manual_takeover(origin='tasking_page_transition')
                    finally:self.cycle_pausing=False
                    if result['state']!='manual':
                        gate.phase='blocked';self.stop_tasking_follow();return
                    flow=self.audio_workflow
                    self.cycle_resume_folder=getattr(flow,'audio_folder',None)
                    self.cycle_resume_marker=getattr(flow,'question_marker',())
                    gate.paused()
                    self.status.set('已切到 Outlier 操作计时，答题暂停；旧停止请求已取消。完成开工和共享、启动 Timer 后，回 TTS 自动核对并接续。')
                elif action=='start':
                    future=getattr(self,'task_future',None)
                    if future is not None and not future.done():
                        gate.phase='waiting';return self.root.after(100,lambda:self.poll_tasking_follow(observer))
                    old_flow=self.audio_workflow
                    old_analysis=getattr(old_flow,'analysis_done',None)
                    if (getattr(old_flow,'analysis_started_at',None) is not None
                            and old_analysis is not None and not old_analysis.is_set()):
                        gate.phase='waiting'
                        self.status.set('等待旧题模型后台退出，保留录音；不会并发继续同一份记录。')
                        return self.root.after(100,lambda:self.poll_tasking_follow(observer))
                    if self.select_window()!=self.cycle_target:
                        self.stop_tasking_follow();self.status.set('远程目标已改变，请重新准备。');return
                    from tasking_cycle import same_cycle_question
                    folder=self.cycle_resume_folder
                    same=bool(folder and same_cycle_question(self.cycle_resume_marker,page.get('marker',())))
                    self.cycle_dispatching=True
                    try:
                        if same:self.resume_remote(folder)
                        elif folder and not dict(page.get('marker',())).get('prompt'):
                            self.status.set('旧题记录已保留；当前题号未确认，保持显示题号后再重新准备。')
                        else:self._run_integrated_now()
                    finally:self.cycle_dispatching=False
                    future=getattr(self,'task_future',None)
                    if future is None or future.done():
                        self.stop_tasking_follow();return
                    gate.phase='running'
        except queue.Empty:pass
        self.root.after(100,lambda:self.poll_tasking_follow(observer))

    def run_integrated(self):
        from task_modes import route_selected_mode
        if route_selected_mode(self):return
        setting=getattr(self,'follow_tasking',None)
        if setting is not None and setting.get() and not getattr(self,'cycle_dispatching',False):
            return self.prepare_tasking_follow()
        return self._run_integrated_now()

    def confirmed_start(self):
        """Explicit handoff; never wait for passive portal/OCR observations."""
        from task_modes import ARENA, CONVERSATION, route_selected_mode
        if (getattr(self,'task_mode',None) is not None and self.task_mode.get()==CONVERSATION
                and getattr(self,'conversation_prewarm_state',None)=='warming'):
            self.status.set('正在提前加载识别资源，预热完成后“开始新一轮”恢复可用。');return
        if getattr(self,'task_mode',None) is not None and self.task_mode.get()==ARENA:
            route_selected_mode(self)
            return
        if self.local_work_pending():
            self.status.set('上一轮后台仍在退出，完成后“开始新一轮”会恢复可用。');return
        if not self.guard_ready():
            self.refresh_guard_for_start()
            return
        future=getattr(self,'task_future',None)
        flow=getattr(self,'audio_workflow',None)
        self.stop_tasking_follow()
        from round_handover import fence_previous_rounds
        ready,previous_runs=fence_previous_rounds(ROOT,[getattr(self,'guard_run_id','')])
        if not ready:
            self.status.set('旧轮已经开始停 Timer，尚未安全结束；请等待结果，核对并恢复计时后再点此按钮。')
            self.root.bell();return
        # Scope the historical-warning exemption to this synchronous call only.
        # No delayed callback can start answering after Stop/manual takeover.
        self.acknowledged_timer_runs=set(previous_runs)
        self.confirmed_round_start=True
        try:
            # Both task modes need the same idle-guardian refresh and durable
            # previous-round fence. Routing first left conversation mode stuck
            # on an old guardian build after an application update.
            if route_selected_mode(self):return
            self._run_integrated_now()
        finally:self.confirmed_round_start=False

    def local_work_pending(self):
        """A completed worker future overrides stale per-question flags."""
        future=getattr(self,'task_future',None)
        flow=getattr(self,'audio_workflow',None)
        if future is not None and not future.done():return True
        if (getattr(flow,'analysis_started_at',None) is not None and
                not flow.analysis_done.is_set()):return True
        return bool(future is None and flow is not None and not flow.finished.is_set())

    def refresh_guard_for_start(self,on_ready=None):
        """Refresh a pinned idle guardian asynchronously for an explicit start.

        Stop/manual takeover invalidates the callback through generation.
        The guardian's maintenance routine refuses any active timer work.
        """
        if getattr(self,'guard_update_in_progress',False) or self.local_work_pending():return
        from fault_guard import source_build,GUARD_BUILD
        if source_build(ROOT)!=GUARD_BUILD:
            self.status.set('助手代码已更新，当前窗口仍加载旧版。请关闭并重新打开助手，再点击“开始新一轮”。');return
        worker=getattr(self,'guard_update_thread',None)
        if worker is not None and worker.is_alive():
            self.status.set('上次监护更新仍在退出，请稍后重试；未重复启动更新。');return
        from queue import Queue
        results=Queue()
        generation=getattr(self,'generation',0)
        self.guard_update_in_progress=True
        self.status.set('正在自动更新空闲监护；核对版本和心跳后开始新一轮。')
        def work():
            from fault_guard import restart_idle_guard
            try:results.put((True,restart_idle_guard(ROOT)))
            except Exception as exc:results.put((False,str(exc)))
        self.guard_update_thread=threading.Thread(target=work,daemon=True)
        self.guard_update_thread.start()
        deadline=time.monotonic()+10
        updated=False
        def poll():
            nonlocal updated
            if generation!=getattr(self,'generation',0):
                self.guard_update_in_progress=False;return
            if not updated:
                try:success,message=results.get_nowait()
                except queue.Empty:
                    if time.monotonic()>=deadline:
                        self.guard_update_in_progress=False
                        self.status.set('监护更新等待超时，答题尚未开始；后台退出后可重试。');return
                    self.root.after(100,poll);return
                if not success:
                    self.guard_update_in_progress=False
                    self.status.set(message);return
                updated=True
            if generation!=getattr(self,'generation',0):
                self.guard_update_in_progress=False
                return
            from fault_guard import guard_compatibility
            ready,message=guard_compatibility(ROOT)
            if ready:
                self.guard_update_in_progress=False
                (on_ready or self.confirmed_start)();return
            if time.monotonic()>=deadline:
                self.guard_update_in_progress=False
                self.status.set('空闲监护更新后尚未就绪：'+message);return
            self.root.after(100,poll)
        self.root.after(100,poll)

    def confirmed_resume(self,folder):
        """Explicit saved-round handoff after a deliberate app reload."""
        if not self.guard_ready():
            self.refresh_guard_for_start(on_ready=lambda:self.confirmed_resume(folder))
            return
        from round_handover import fence_previous_rounds
        ready,runs=fence_previous_rounds(ROOT,[getattr(self,'guard_run_id','')])
        if not ready:
            self.status.set('旧轮停止操作尚未退出，不能恢复保存题目。');return
        self.acknowledged_timer_runs=set(runs)
        self.confirmed_round_start=True
        try:self.resume_remote(folder)
        finally:self.confirmed_round_start=False

    def _run_integrated_now(self):
        from task_modes import route_selected_mode
        if route_selected_mode(self):return
        if not self.guard_ready():return
        if not IntegratedApp.timer_restart_allowed(self):return
        future=getattr(self,'task_future',None)
        if future is not None and not future.done():return
        if self.local_work_pending():
            self.audio_status.set('上一题仍在运行或分析，请等待完成再开启联合流程。'); return
        if self.audio_workflow and self.audio_workflow.comparison_record and self.audio_workflow.comparison_record.data['human'] is None:
            self.audio_workflow.comparison_record.update(review_state='not_confirmed')
        previous_observer=getattr(self.audio_workflow,'rating_observer',None)
        if previous_observer: previous_observer.stopped.set()
        try:
            settings=Settings(1,2,float(self.pause_min.get()),
                float(self.pause_max.get()),int(self.scroll_max.get()),float(self.after_b_pause.get()),
                short_enabled=self.short_enabled.get(),short_count=int(self.short_count.get()),
                short_min=float(self.short_min.get()),short_max=float(self.short_max.get()),scroll_after=self.scroll_after.get(),
                auto_mode=True)
            settings.validate(); hwnd=self.select_window(); self.activate(hwnd)
        except Exception as exc:
            self.status.set(str(exc)); return
        for key in self.rating_table.get_children():
            title=self.rating_table.item(key,'values')[0]
            self.rating_table.item(key,values=(title,'等待本题录音与分析'))
        self.audio_status.set('正在确认题型和播放器；确认后准备录音并开始播放。')
        self.result_context.set('正在创建本题新录音；上题记录已保留，旧结果已清空。')
        self.task_type.set('自动识别：正在核对页面')
        self.refresh_task_labels()
        self.audio_workflow=None
        self.question_stage.set('本轮第 1 题 · 识别当前题')
        self.model_duration.set('—')
        self.question_duration.set('—')
        self.model_seen=False
        self.start_human_timer()
        for answer,reason in self.human_fields.values():
            answer.set(''); reason.set('')
        required_previous=getattr(self,'required_previous_marker',None)
        self.required_previous_marker=None
        initial_sequence=getattr(self,'manual_next_sequence',1) if required_previous else 1
        def work(event,send):
            if event.wait(.6): return
            # OCR loading may take several seconds after the UI-side activation.
            # Reacquire only at this explicit start, never during user takeover.
            self.activate(hwnd)
            if event.wait(.2): return
            if not foreground(hwnd):
                raise RuntimeError('启动时未能激活所选远程窗口；尚未开始识别、录音或播放。请点击远程窗口标题栏或空白处，再点击开始；仅移入鼠标不会获得焦点。')
            from dataclasses import replace
            from continuous_runner import ContinuousRunner
            from assistant import u
            if not required_previous and foreground(hwnd):
                if self.detector is None:
                    from vision import Detector
                    self.detector=Detector()
                from conversation_entry import read_entry_profile,save_entry_audit
                entry_image=None
                entry_began=time.monotonic()
                try:
                    entry_image=grab(hwnd,max_width=4096,max_height=2400)[0]
                    profile=read_entry_profile(self.detector,entry_image)
                except RuntimeError as exc:
                    save_entry_audit(ROOT,entry_image,self.detector,None,time.monotonic()-entry_began,
                                     error=type(exc).__name__+': '+str(exc))
                    raise RuntimeError('启动入口识别失败，已保存原始画面和错误；未进入旧 Input/A/B 搜索。'+str(exc)) from exc
                save_entry_audit(ROOT,entry_image,self.detector,profile,time.monotonic()-entry_began)
                if profile=='unverified_conversation':
                    raise RuntimeError('已看到对话任务线索，但完整说明或播放器尚未核验；已保存现场，不再用旧 Input/A/B 识别反复搜索。')
                if profile is not None:
                    if event.is_set():return
                    from conversation_auto import conversation_work
                    send('status','识别到参考声音双人对话，转入双人对话听评流程。' if profile=='reference_persona' else
                         '已核验无参考对话说明，转入现有 A/B 完整听录流程；听完后再确认实际评分字段。')
                    return conversation_work(self,hwnd)(event,send)
            def factory():
                nonlocal required_previous
                if self.detector is None:
                    send('status','加载识别模型；加载失败会自动重试。')
                    from vision import Detector
                    self.detector=Detector()
                if required_previous:
                    first=self.detector.read_question_marker(grab(hwnd)[0])
                    if event.wait(.3):raise RuntimeError('已取消人工换题核对')
                    second=self.detector.read_question_marker(grab(hwnd)[0])
                    verify_manual_next_question(required_previous,first,second)
                    required_previous=None
                flow=RecordedWorkflow(hwnd,self.detector,event,send,grab,replace(settings),ROOT)
                self.audio_workflow=flow
                return flow
            def remote_ready():
                try:grab(hwnd)
                except Exception:return False
                return True
            ContinuousRunner(event,send,factory,remote_ready,
                lambda:bool(u.GetAsyncKeyState(0x1B)&0x8000),
                max_questions=getattr(self,'question_limit',None)).run(initial_sequence=initial_sequence)
        self.start_task(work)


if __name__=='__main__':
    import argparse,atexit
    from single_instance import SingleInstance
    parser=argparse.ArgumentParser();parser.add_argument('--resume',type=Path)
    parser.add_argument('--conversation-resume',type=Path,help='核验同题完整录音与分析后恢复复听，禁止自动提交')
    parser.add_argument('--conversation-capture-resume',type=Path,help='核验同题已完整采集的单段，缺少的段仍需完整录制')
    parser.add_argument('--test-mode',action='store_true',help='测试故障或暂停只停止助手，不操作网页 Timer')
    parser.add_argument('--conversation-test',action='store_true',help='自动听评与回填现场验收，停在真实提交前')
    parser.add_argument('--conversation-direct-review',action='store_true',help='当前单项对话题：直接音频分段笔记，供在线复核，禁止自动投票')
    parser.add_argument('--conversation-cpu-review',action='store_true',help='使用本机 CPU 完整音频笔记，仅配合在线代理逐题复核提交')
    parser.add_argument('--conversation-gpu-only',action='store_true',help='模型必须使用 GPU，启动失败时明确报错，不回退 CPU')
    parser.add_argument('--conversation-auto-submit',action='store_true',help='用户授权后自动回填完整候选并单次提交')
    parser.add_argument('--review-only',action='store_true',help='现场验证评分与回填，禁止自动提交')
    parser.add_argument('--agent-assisted-submit',action='store_true',help='仅允许在线代理对同题录音、全部选项和理由逐题签发的单次提交；不是模型无人提交')
    parser.add_argument('--arena-test',action='store_true',help='在主窗口打开 A/B 评审模式')
    parser.add_argument('--question-limit',type=int,help='完成指定题数后停止继续答题')
    parser.add_argument('--conversation-sequence-start',type=int,default=1,help='同一线上测试恢复后接续显示的题序')
    parser.add_argument('--session-until',help='本次测试结束时间，带时区的 ISO 8601 时间')
    args=parser.parse_args()
    if args.conversation_cpu_review and not args.agent_assisted_submit:
        parser.error('CPU audio review requires the evidence-review workflow')
    if args.review_only and args.agent_assisted_submit:parser.error('review-only prohibits every programmatic submission')
    if args.conversation_direct_review and args.conversation_auto_submit:
        parser.error('direct audio notes cannot enable automatic voting or submission')
    session_until=None
    if args.session_until:
        try:
            session_until=datetime.fromisoformat(args.session_until)
            if session_until.utcoffset() is None:raise ValueError('timezone required')
        except ValueError:parser.error('session-until requires an ISO 8601 datetime with timezone')
    if args.question_limit is not None and args.question_limit<1:parser.error('question-limit must be positive')
    if args.conversation_sequence_start<1:parser.error('conversation-sequence-start must be positive')
    if args.review_only:RecordedWorkflow.auto_submit=False
    instance=SingleInstance(ROOT)
    if not instance.acquire():
        restored=instance.show_existing()
        if not restored:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None,'助手已在运行，但暂时无法显示窗口。请稍候再打开；没有启动第二个答题进程。','自动答题助手',0x40)
        raise SystemExit(0)
    # Keep the guard through executor cleanup, not just the Tk mainloop.
    # A closing window must not allow a second worker to start too early.
    atexit.register(instance.close)
    from runtime_diagnostics import install
    callback_report=install()
    app=IntegratedApp()
    if session_until is not None:
        remaining=(session_until-datetime.now(session_until.tzinfo)).total_seconds()
        app.root.after(max(1,int(remaining*1000)),lambda:app.stop(reason='已到约定的本次线上测试结束时间。'))
    app.conversation_auto_submit=args.conversation_auto_submit and not args.review_only
    app.conversation_agent_assisted_submit=args.agent_assisted_submit
    app.conversation_direct_audio_review=args.conversation_direct_review
    app.conversation_cpu_audio_review=args.conversation_cpu_review
    app.conversation_gpu_only=args.conversation_gpu_only
    from agent_review_display import install as install_agent_review_display
    install_agent_review_display(app)
    if args.conversation_auto_submit or args.agent_assisted_submit:
        from task_modes import CONVERSATION
        app.task_mode.set(CONVERSATION)
    app.question_limit=args.question_limit
    app.conversation_sequence_start=args.conversation_sequence_start
    app.conversation_continuous=args.question_limit is None
    if args.test_mode or args.conversation_test or args.arena_test:app.test_mode_var.set(True)
    app.conversation_resume_folder=args.conversation_resume
    app.conversation_capture_resume_folder=args.conversation_capture_resume
    if args.conversation_test:
        from task_modes import CONVERSATION
        app.task_mode.set(CONVERSATION)
        app.conversation_test_before_submit=True
    if callback_report:
        def callback_failed(kind,value,tb):
            callback_report(kind,value,tb)
            try:app.stop(reason='助手界面回调失败：'+kind.__name__)
            except Exception:
                import sys
                callback_report(*sys.exc_info())
        app.root.report_callback_exception=callback_failed
    if args.arena_test:
        from task_modes import ARENA
        app.task_mode.set(ARENA)
    elif args.resume:
        from task_modes import LEGACY
        app.task_mode.set(LEGACY)
        app.root.after(500,lambda:app.confirmed_resume(args.resume))
    elif args.conversation_resume:
        from task_modes import CONVERSATION
        app.task_mode.set(CONVERSATION)
        app.status.set('同题恢复已准备；点击“开始新一轮”核验录音、评分与理由。'+
            ('在线听评逐题确认后，自动单次提交并接续下一题。' if app.conversation_agent_assisted_submit else
             '核验完整后自动单次提交。' if app.conversation_auto_submit and not getattr(app,'conversation_test_before_submit',False)
             else '本次保留网页，供你核对后提交。'))
    from conversation_fast_start import prewarm
    prewarm(app)
    app.root.mainloop()
