"""Phase 1: follow autoplay, replay, read rating rows, stop. No audio scoring."""
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import random
import time
import cv2

from human_mouse import HumanMouse, Cancelled
from playback import Reading, RoundTracker, read_players, read_players_quick, PlaybackEvidenceError, has_zero_duration
from rating_reader import read_rating_page
from vision import stable_target, glyph_state, scene_difference, locate_players


def player_press_box(button):
    """Use the central hit area; do not rely on the control rim being clickable."""
    x,y,w,h=button
    return (x+w*.35,y+h*.35,w*.30,h*.30)


def other_players_quiet(before, latest, selected):
    """Locked prerequisite players cannot be playing; require agreement."""
    return all(r.state == 'idle' or
               (r.state == 'locked' and name in before and before[name].state == 'locked')
               for name,r in latest.items() if name != selected)


def playback_control_difference(before,after,button):
    """Ignore browser/task clocks outside the verified player before Play."""
    if before.shape!=after.shape:return float('inf')
    x,y,w,h=button
    left=max(0,round(x+w*1.85));right=min(before.shape[1],round(x+w*7))
    top=max(0,y);bottom=min(before.shape[0],y+h)
    if left>=right or top>=bottom:return float('inf')
    return scene_difference(before[top:bottom,left:right],after[top:bottom,left:right])


class ClickRecheck(RuntimeError):
    """A pre-press check failed; no mouse-down has occurred."""


class PlaybackClickBlocked(RuntimeError):
    """Repeated pre-press checks failed without sending a click."""


class ControlChanged(RuntimeError):
    """A short-preview control changed before mouse-down."""


class PauseUnconfirmed(RuntimeError):
    """The bounded pause check did not establish that playback is idle."""


class ReplayFinished(RuntimeError):
    """Analysis finished before a supplemental mouse press."""


class LocationUnconfirmed(RuntimeError):
    """Read-only location may be attempted again before any playback."""


class PlaybackDidNotStart(PlaybackEvidenceError):
    pass


class PageUnconfirmed(RuntimeError):
    """One changed frame is re-observed, never used for a mouse press."""


@dataclass
class Settings:
    replay_min: int = 2
    replay_max: int = 4
    pause_min: float = 1.0
    pause_max: float = 3.0
    max_scrolls: int = 12
    after_b_pause: float = 1.0
    short_enabled: bool = False
    short_count: int = 6
    short_min: float = .4
    short_max: float = 1.2
    scroll_after: bool = True
    player_order: tuple = ('Input','A','B')
    auto_mode: bool = False

    def validate(self):
        if self.player_order not in (('Input','A','B'),('A','B')): raise ValueError('不支持的题型。')
        if not 1 <= self.replay_min <= self.replay_max <= 12: raise ValueError('重听次数需为 1～12（第一遍固定重听 Input），最小值不能超过最大值。')
        if not 0 <= self.pause_min <= self.pause_max <= 15: raise ValueError('停顿需为 0～15 秒，最小值不能超过最大值。')
        if not 1 <= self.max_scrolls <= 30: raise ValueError('最多滚动段数需为 1～30。')
        if not 0 <= self.after_b_pause <= 10: raise ValueError('B 结束后停顿需为 0～10 秒。')
        if not 3 <= self.short_count <= 30: raise ValueError('短听次数需为 3～30。')
        if not .3 <= self.short_min < self.short_max <= 3: raise ValueError('短听时间需为 0.3～3 秒，最短必须小于最长。')


class Workflow:
    def __init__(self, hwnd, detector, event, send, grab, settings, root):
        settings.validate()
        self.hwnd, self.detector, self.event, self.send, self.grab = hwnd, detector, event, send, grab
        # A shared OCR engine survives questions; playback history must not.
        if hasattr(self.detector,'__dict__'):
            self.detector.timer_history={}
            self.detector.player_read_cache={}
            self.detector.timer_failures={}
        self.settings = settings
        self.rng = random.Random()
        self.mouse = HumanMouse(hwnd, event, self.rng)
        self.mouse.on_pause = lambda text: self.status(text)
        self.mouse.on_interference = lambda **data:self.log('manual_input_pause',**data)
        self.directory = Path(root)/'artifacts'/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.targets = {}
        self.identity = None
        self.last_image = None
        self.last_readings = {}
        self.known_readings = {}
        self.locked_start = False
        self.log('session_start', settings=asdict(settings))

    def log(self, kind, **data):
        with (self.directory/'events.jsonl').open('a', encoding='utf-8') as file:
            file.write(json.dumps({'time': datetime.now().isoformat(), 'event': kind,
                **({'task_id':self.task_tracking['task_id']} if getattr(self,'task_tracking',None) else {}),
                **data}, ensure_ascii=False)+'\n')

    def status(self, text):
        from worker_watch import pulse
        pulse('workflow_status')
        self.send('status', text)

    def snapshot(self):
        from worker_watch import pulse
        pulse('page_snapshot')
        if getattr(self,'observing_playback',False):
            getattr(self.mouse,'check_observation',self.mouse.check)()
        else:self.mouse.check()
        self.last_image = self.grab(self.hwnd)[0]
        return self.last_image

    def preview(self, image, readings, message):
        from dataclasses import replace
        targets = {name: replace(target, state=readings[name].state) if name in readings else target for name, target in self.targets.items()}
        self.send('result', (image, targets, [], message, 'workflow'))

    def parked(self, image, target=None):
        if target:
            x, y, w, h = target.label
            point = (min(image.shape[1]*.94, x+w+self.rng.uniform(2, 7)*target.button[2]), y+self.rng.uniform(.1, .9)*h)
        else:
            region=self.rng.choice(((.06,.18,.20,.72),(.80,.93,.22,.70),(.30,.70,.12,.22)))
            point=(image.shape[1]*self.rng.uniform(*region[:2]),image.shape[0]*self.rng.uniform(*region[2:]))
        self.mouse.move(point, image.shape,slow=target is None)
        self.mouse.wait(self.rng.uniform(.10,.18))

    def identify(self):
        began=time.monotonic()
        order=self.settings.player_order
        args=(self.detector, self.snapshot, self.mouse, self.status)
        if self.settings.auto_mode and not getattr(self,'mode_detected',False):
            image,targets,issues,_=locate_players(*args,required=None,recover_media=self.replace_failed_media)
            from vision import classify_task
            detected,evidence=classify_task(targets,getattr(self.detector,'last_task_lines',[]),image.shape)
            if detected is None:
                raise LocationUnconfirmed('未能确认题型，没有点击。'+ '；'.join(evidence+issues))
            self.settings.player_order=order=detected
            self.mode_detected=True
            self.log('task_mode_detected',player_order=list(order),evidence=evidence)
            self.status('自动识别题型：'+('仅 A/B（无参考音频）' if len(order)==2 else 'Input/A/B（有参考音频）'))
        else:
            image, targets, issues, _ = locate_players(*args,recover_media=self.replace_failed_media) if 'Input' in order else locate_players(*args,required=order,recover_media=self.replace_failed_media)
        targets={name:target for name,target in targets.items() if name in order}
        self.mouse.check()
        self.targets = targets
        self.locked_start = any(t.state == 'locked' for t in targets.values())
        self.preview(image, {}, '识别当前题目播放器')
        if set(targets) != set(order):
            raise LocationUnconfirmed('本次识别未能确认全部播放器（可见不代表 OCR 已读到）。'+ '；'.join(issues))
        # Static transcript strip changes on a new task, not during playback.
        a = targets[order[0]].button
        boundary = min(targets['A'].label[1], targets['B'].label[1])
        left = max(0, targets[order[0]].label[0]-a[2])
        bottom = boundary-4
        top = a[1]+a[3]+3 if 'Input' in order else max(0,bottom-round(image.shape[0]*.23))
        self.identity = (left, top, image.shape[1]-left, bottom-top) if bottom-top > 8 else None
        self.reference = image.copy()
        cv2.imwrite(str(self.directory/'initial.png'), image)
        readings = read_players(self.detector, image, targets)
        self.known_readings = readings.copy()
        self.log('player_durations', readings={n: asdict(r) for n, r in readings.items()})
        self.log('player_location_timing',seconds=round(time.monotonic()-began,3),
                 attempts=getattr(self.detector,'last_search_profile',[]))
        return image, readings

    def replace_failed_media(self,image):
        from media_recovery import replace_failed_media
        return replace_failed_media(self,image)

    def check_page(self, image):
        if image.shape != self.reference.shape: raise RuntimeError('页面尺寸变化，停止本题。')
        boxes = [target.label for name,target in self.targets.items() if not self.locked_start or name == self.settings.player_order[0]]
        if self.identity: boxes.append(self.identity)
        def matches(dx,dy):
            for x,y,w,h in boxes:
                if x+dx<0 or y+dy<0 or x+w+dx>image.shape[1] or y+h+dy>image.shape[0]:return False
                if scene_difference(self.reference[y:y+h,x:x+w],image[y+dy:y+h+dy,x+dx:x+w+dx])>9:return False
            return True
        if matches(0,0):return
        # Remote/browser scroll settling can move every static label and the
        # transcript by one pixel. Require one common offset for all regions,
        # against the original reference (no accumulated drift). A real scroll
        # or changed transcript must still fail before any click.
        if any(matches(dx,dy) for dy in (-1,0,1) for dx in (-1,0,1) if dx or dy):return
        raise PageUnconfirmed('题目内容或布局变化，已停止；不会继承上一题进度。')

    def page_snapshot(self):
        for attempt in range(4):
            image=self.snapshot()
            try:
                self.check_page(image)
                return image
            except PageUnconfirmed:
                if attempt==3:raise
                self.log('page_observation_retry',attempt=attempt+1)
                self.status('画面暂未核对清楚，等待短暂遮挡消失后重新观察；暂不点击。')
                # Keep sampling read-only during playback. Waiting for the
                # pointer to settle here would lose audio transitions again.
                wait=getattr(self.mouse,'wait_observation',self.mouse.wait) if getattr(self,'observing_playback',False) else self.mouse.wait
                wait(.15)

    def observe_players(self):
        """Refresh verified player pixels without re-OCRing the whole page."""
        from dataclasses import replace
        image=self.page_snapshot()
        readings=read_players(self.detector,image,self.targets)
        partial={n:self.targets[n] for n,r in readings.items() if
            r.state=='idle' and r.current is not None and r.total is not None and 0<r.current<r.total}
        if partial:
            # Preserve the original ambiguous endpoint before any reset changes it.
            for name in partial:
                path=self.directory/f'terminal_timer_unconfirmed_{name}.png'
                if not path.exists():cv2.imwrite(str(path),image)
            checked=read_players(self.detector,image,partial,verify_terminal=True)
            self.log('terminal_timer_recheck',before={n:asdict(readings[n]) for n in partial},
                     after={n:asdict(r) for n,r in checked.items()})
            readings.update(checked)
        self.targets={name:replace(target,state=readings[name].state) for name,target in self.targets.items()}
        self.known_readings.update({n:r for n,r in readings.items() if r.total is not None})
        return image,readings

    def read_click_players(self, image, targets, name):
        readings=read_players(self.detector,image,targets)
        reading=readings.get(name)
        if (reading is not None and reading.state=='idle'
                and reading.current is not None and reading.total is not None
                and 0<reading.current<reading.total):
            # Recheck this exact frame, including the final pre-press frame.
            # Never carry a corrected endpoint forward from an older image.
            checked=read_players(self.detector,image,{name:targets[name]},verify_terminal=True)
            if name in checked:
                self.log('click_terminal_timer_recheck',target=name,
                         before=asdict(reading),after=asdict(checked[name]))
                readings[name]=checked[name]
        return readings

    def click(self, name, fast=False):
        for attempt in range(2):
            try:
                return self._click_once(name, fast=fast)
            except ClickRecheck as exc:
                self.log('click_recheck', target=name, attempt=attempt+1, reason=str(exc))
                image = self.snapshot()
                self.check_page(image)
                self.parked(image, self.targets[name])
                if attempt == 1:
                    raise PlaybackClickBlocked(f'{name} 点击前两次核对未通过，未按下鼠标。详情见 click_recheck 日志。') from exc
                self.status(f'{name} 点击前状态暂不一致，已移开鼠标重新核对（{attempt+1}/2）。')
                self.mouse.wait(.35)

    def _click_once(self, name, fast=False):
        if getattr(self, 'supplemental', False) and self.stop_replays():
            raise ReplayFinished()
        if self.targets[name].state == 'locked':
            raise RuntimeError(f'{name} 尚未解锁，不点击灰色按钮。')
        self.status(f'准备自然点击 {name}，正在重新核对标签、状态和时间。')
        image = self.snapshot()
        self.check_page(image)
        # The continuous loop has kept the labels and transcript in view and
        # checked them on every frame. Reuse only those validated coordinates;
        # full OCR is unnecessary after B ends and would add seconds of latency.
        targets = self.targets.copy() if fast else self.detector.detect(image)[0]
        self.mouse.check()
        if name not in targets or not stable_target(self.targets[name], targets[name]):
            # Cached state can differ after a completed round; geometry remains decisive.
            old = self.targets[name]
            from dataclasses import replace
            if name not in targets or not stable_target(replace(old, state=targets[name].state), targets[name]):
                raise RuntimeError(f'{name} 的对应位置发生变化，没有点击。')
        readings = self.read_click_players(image, targets, name)
        if any(reading.state == 'active' for reading in readings.values()):
            raise RuntimeError('仍有音频正在播放，没有点击。')
        if name not in readings or readings[name].state != 'idle': raise RuntimeError('目标不是停止状态，没有点击。')
        target = targets[name]
        # Keep the pointer off the icon for the last unobstructed observation.
        bx, by, bw, bh = target.button
        fresh = self.snapshot()
        self.check_page(fresh)
        if playback_control_difference(image, fresh,target.button) > 2 or glyph_state(fresh, target.button) != 'idle':
            raise RuntimeError('移动鼠标期间页面变化，没有点击。')
        def before_press():
            if getattr(self, 'supplemental', False) and self.stop_replays():
                raise ReplayFinished()
            latest = self.snapshot()
            self.check_page(latest)
            if playback_control_difference(fresh, latest,target.button) > 2:
                raise RuntimeError('即将点击时页面变化，已取消点击。')
            # A remote cursor is rendered into the screenshot and may obscure
            # this icon after moving onto it. Use its unchanged timer plus the
            # preceding clear idle sample; other players must still be idle.
            latest_readings = self.read_click_players(latest, targets, name)
            if not other_players_quiet(readings, latest_readings, name):
                raise ClickRecheck('其他播放器状态暂不确定：'+str({n: asdict(r) for n, r in latest_readings.items()}))
            now_reading, before = latest_readings[name], readings[name]
            timer_changed = (now_reading.current is not None and before.current is not None
                             and (now_reading.current, now_reading.total) != (before.current, before.total))
            known = self.known_readings.get(name)
            zero_start=(before.current==0 and now_reading.current==0 and now_reading.state=='idle')
            duration_known = before.total is not None or (known is not None and known.total is not None) or zero_start
            if (not getattr(self,'supplemental',False)
                    and (before.current not in (0,before.total) or before.current is None
                         or now_reading.current is None
                         or now_reading.current not in (0,now_reading.total))):
                raise ClickRecheck('首轮起点未确认，未按下播放按钮。')
            if now_reading.state == 'active' or timer_changed or not duration_known:
                raise ClickRecheck(f'目标按下前核对：before={asdict(before)}; now={asdict(now_reading)}; duration_known={duration_known}')
        self.mouse.click_box(player_press_box(target.button), fresh.shape, before_press=before_press)
        self.log('play_click', target=name,click=getattr(self.mouse,'last_click',None))
        self.parked(fresh, target)

    def await_chain(self, expected, initial=None):
        previous=getattr(self,'observing_playback',False)
        self.observing_playback=True
        try:return self._await_chain(expected,initial)
        finally:self.observing_playback=previous

    def _await_chain(self, expected, initial=None):
        prepared=getattr(self,'validation_prepared_tracker',None)
        if prepared is not None and prepared[0]==tuple(expected):
            tracker=prepared[1];self.validation_prepared_tracker=None
        else:tracker = getattr(self, 'tracker_type', RoundTracker)(expected, self.known_readings)
        carry=getattr(self,'first_round_successor',None)
        if tuple(expected)==('B',) and carry is not None and carry.started:
            tracker.segments['B']=carry
            self.first_round_successor=None
        follow_successor=(tuple(expected)==('A',) and
            tuple(getattr(getattr(self,'settings',None),'player_order',()))==('A','B')
            and not getattr(self,'supplemental',False))
        if follow_successor:
            from playback import Segment
            self.first_round_successor=Segment()
            if 'B' in self.known_readings:self.first_round_successor.seed(self.known_readings['B'])
        started = time.monotonic()
        readings = initial
        observed = {}
        guide_at = 0
        missing_since = {name: None for name in expected}
        unclear_since={name:None for name in expected}
        zero_duration_seen=set()
        lost_state_since={name:None for name in expected}
        while True:
            if getattr(self,'supplemental',False) and self.stop_replays():
                self.status('模型结果已就绪，核对并暂停补听，准备填写评价。')
                self.finish_supplemental_playback()
                self.log('replay_interrupted_by_model',expected=list(expected))
                return
            image = self.page_snapshot()
            # A caller's initial readings belong to its older screenshot. Never
            # attach them to this newly captured frame or recording timestamp.
            # Completed predecessors still need a fresh icon check, but their
            # unreadable terminal digits must not delay sampling a short successor.
            pending={n:t for n,t in self.targets.items()
                     if n not in tracker.segments or not tracker.segments[n].done}
            observed_names=tuple(expected)+(('B',) if follow_successor and 'B' not in expected else ())
            short_chain=(all((getattr(self.known_readings.get(n),'total',None) or 0)>0 for n in observed_names)
                         and any(0<(getattr(self.known_readings.get(n),'total',None) or 0)<=5 for n in observed_names))
            readings=(read_players_quick(self.detector,image,pending,self.known_readings)
                      if short_chain else read_players(self.detector,image,pending))
            # Recheck a stopped partial clock on THIS frame before Segment
            # can mistake compressed 19 -> 10 digits for an early pause.
            terminal_partial={n:t for n,t in pending.items() if n in readings
                and n in tracker.segments and tracker.segments[n].started
                and readings[n].state=='idle' and readings[n].total is not None
                and readings[n].current is not None
                and 0<readings[n].current<readings[n].total}
            if terminal_partial:
                checked=read_players(self.detector,image,terminal_partial,verify_terminal=True)
                self.log('playback_terminal_timer_recheck',
                    before={n:asdict(readings[n]) for n in terminal_partial},
                    after={n:asdict(r) for n,r in checked.items()})
                for name,value in checked.items():
                    if value.total==readings[name].total:
                        readings[name]=value
            for name,target in self.targets.items():
                if name not in pending:
                    readings[name]=Reading(glyph_state(image,target.button))
            for name in expected:
                value=readings.get(name)
                segment=tracker.segments.get(name)
                if (value and segment and segment.started and not segment.done and segment.total is not None
                        and value.total is not None and value.total!=segment.total):
                    # Keep the conflicting raw OCR in diagnostics, not in the
                    # accepted clock journal. A changed page is separately
                    # checked before every observation/action.
                    self.log('playback_duration_conflict',target=name,observed=asdict(value),
                             established_total=segment.total,action='resample_current_frame')
                    readings[name]=Reading(value.state)
            from evaluation_validation import partial_timer_probe,verify_partial_timer_probe
            validation_probe=partial_timer_probe(self,readings,expected,tracker)
            now = time.monotonic()
            if follow_successor and 'B' in readings:
                self.first_round_successor.observe(readings['B'],now)
            self.last_readings = {name: asdict(reading) for name, reading in readings.items()}
            self.log('playback_sample', expected=list(expected), elapsed=round(now-started, 3), readings=self.last_readings)
            for name in expected:
                reading = readings.get(name, Reading('unknown'))
                if reading.total is not None:
                    zero_duration_seen.discard(name)
                    missing_since[name] = None
                    self.known_readings[name] = reading
                else:
                    if has_zero_duration(self.detector,name):
                        zero_duration_seen.add(name)
                    segment=tracker.segments[name]
                    waiting_for_duration=(not segment.done and (segment.started or reading.state=='active'))
                    if not waiting_for_duration:missing_since[name]=None
                    elif missing_since[name] is None:
                        missing_since[name]=now
                        self.log('playback_duration_wait_started',target=name,elapsed=round(now-started,3),
                                 basis='observed_playback_not_locked_wait')
                    if (waiting_for_duration and segment.total is None and
                            now-missing_since[name] >= 12):
                        if name in zero_duration_seen:
                            from playback import MediaDurationUnavailable
                            raise MediaDurationUnavailable(f'{name} 播放期间网页显示 0:00 / 0:00，12 秒内仍无有效总时长；'
                                '媒体时长未就绪，未消耗完整重录次数，原始录音已保留。请检查网页媒体加载状态。')
                        raise PlaybackEvidenceError(f'{name} 连续 12 秒未读清总时长，无法建立计时。')
                segment=tracker.segments.get(name)
                # A readable active/idle icon still tells us which player is
                # running. Once its duration is known, missing integer OCR is
                # auxiliary uncertainty, not loss of the whole first round.
                # Segment's completion/stall checks remain in force.
                critical=bool(segment and segment.started and not segment.done and
                    (reading.state=='unknown' or segment.total is None and reading.total is None))
                if critical:
                    if lost_state_since[name] is None:lost_state_since[name]=now
                    if now-lost_state_since[name]>=12:
                        raise PlaybackEvidenceError(f'{name} 连续 12 秒未看清播放图标或总时长，重新核对完整首轮。')
                else:lost_state_since[name]=None
                unclear=bool(segment and segment.started and not segment.done and
                    (reading.state=='unknown' or reading.current is None or reading.total is None))
                if unclear:
                    if unclear_since[name] is None:
                        unclear_since[name]=now
                        self.log('playback_reading_unclear',target=name)
                elif unclear_since[name] is not None:
                    self.log('playback_reading_recovered',target=name,seconds=round(now-unclear_since[name],3))
                    unclear_since[name]=None
            finished = tracker.observe(readings, now)
            verify_partial_timer_probe(self,validation_probe,tracker)
            guidance=getattr(self,'playback_guidance',None)
            if guidance:guidance(image,readings,now)
            if (getattr(self,'pending_play_start',None)==expected[0]
                    and not tracker.segments[expected[0]].started and now-started>=4):
                raise PlaybackDidNotStart(f'{expected[0]} 点击后 4 秒仍未确认开始播放。')
            for name, segment in tracker.segments.items():
                state = (segment.started, segment.done)
                if observed.get(name) != state:
                    self.log('playback_state', target=name, started=state[0], done=state[1], reading=asdict(readings[name]))
                    observed[name] = state
            message = tracker.summary(readings)
            self.preview(image, readings, message)
            self.status(message+('；人工操作时继续观察，Esc 停止。' if getattr(self,'observation_only_playback',False) else '；移动鼠标或按 Esc 可停止。'))
            if finished:
                self.log('chain_completed', expected=list(expected))
                cv2.imwrite(str(self.directory/f'chain_end_{time.time_ns()}.png'), image)
                return
            active = next((r for r in readings.values() if r.state == 'active'), None)
            if (active and self.identity and now-guide_at >= 5
                    and not getattr(self,'observation_only_playback',False)):
                x, y, w, h = self.identity
                # Approximate visual reading guidance; no word-level alignment.
                # Keep the cursor in transcript text, away from player controls.
                if h > 12 and active.current is not None and active.total:
                    progress = min(.99, active.current/active.total)
                    rows = max(1, min(5, int(h/24)))
                    row = min(rows-1, int(progress*rows))
                    fraction = (progress*rows) % 1
                    right = min(x+w, image.shape[1]*.85)
                    point = (x+max(1, right-x)*(.08+.8*fraction), y+min(h-4, 8+row*24))
                    self.mouse.move(point, image.shape, slow=not getattr(self,'fast_navigation',False),
                                    quick=getattr(self,'fast_navigation',False))
                guide_at = now
            # Autoplay may have an arbitrary gap. Keep observing instead of
            # timing out the round merely because the next item has not begun.
            # One-second clips need several actual samples, including their
            # autoplay transition. Keep full recording checks unchanged.
            short_transition=any(r.state=='active' and r.total is not None
                and (r.total<=2 or (r.current is not None and r.total-r.current<=1))
                for r in readings.values())
            getattr(self.mouse,'wait_observation',self.mouse.wait)(.08 if short_transition else .35)
            readings = None

    def settle_and_follow(self, selected):
        # A replay may or may not retain autoplay. Observe rather than assume.
        self.await_chain((selected,))
        if getattr(self,'supplemental',False) and self.stop_replays(): return
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            if getattr(self,'supplemental',False) and self.stop_replays():
                self.finish_supplemental_playback()
                return
            image = self.snapshot(); self.check_page(image)
            readings = read_players(self.detector, image, self.targets)
            active = [name for name, reading in readings.items() if reading.state == 'active']
            if active:
                order = self.settings.player_order
                index = order.index(active[0])
                self.status('重听触发了后续自动播放，等待其结束。')
                self.await_chain(order[index:], readings)
                if getattr(self,'supplemental',False) and self.stop_replays(): return
                deadline = time.monotonic()+3
            self.mouse.wait(.35)

    def inspect_ratings(self):
        found, stationary = {}, 0
        for step in range(self.settings.max_scrolls+1):
            image = self.snapshot()
            dimensions, submit = read_rating_page(self.detector, image)
            self.mouse.check()
            for dimension in dimensions:
                key = dimension['name'].lower().strip()
                found[key] = dimension
            cv2.imwrite(str(self.directory/f'rating_page_{step:02d}.png'), image)
            self.send('dimensions', list(found.values()))
            self.send('result', (image, {}, [], f'查看评价区域：已读到 {len(found)} 个维度', 'workflow'))
            self.log('rating_page', step=step, dimensions=dimensions, submit_visible=submit)
            if submit or step == self.settings.max_scrolls or stationary >= 2:
                reason = '已看到 Submit（未点击）' if submit else '达到滚动上限或页面不再移动'
                self.status(f'本轮结束：{reason}，已读到 {len(found)} 个维度；没有填写或提交。记录：{self.directory.name}')
                break
            self.status(f'分段下滚 {step+1}/{self.settings.max_scrolls}，仅查看要求。')
            self.mouse.scroll(image.shape, down=True, notches=self.rng.randint(1, 3))
            after = self.snapshot()
            stationary = stationary+1 if scene_difference(image, after) < .5 else 0
        (self.directory/'dimensions.json').write_text(json.dumps(list(found.values()), ensure_ascii=False, indent=2), encoding='utf-8')

    def preview_control(self, name, box, expected, reset=False):
        if expected=='idle' and getattr(self,'supplemental',False) and self.stop_replays(): raise ReplayFinished()
        image = self.snapshot(); self.check_page(image)
        target = self.targets[name]
        if glyph_state(image, target.button) != expected:
            raise ControlChanged('播放器状态已变化，重新观察而不点击。')
        fast_pause=False
        if expected=='active':
            # Read the timer while the pointer is clear. OCR underneath the
            # pointer in before_press used slow fallback retries and could let
            # a short clip finish before the pause was actually pressed.
            observed=getattr(self,'preview_active_since',None)
            known=getattr(self,'known_readings',{}).get(name)
            fast_pause=bool(getattr(self,'supplemental',False) and observed and observed[0]==name
                            and known and known.total is not None
                            and 0<=time.monotonic()-observed[1]<known.total-1)
            if not fast_pause:
                reading=read_players(self.detector,image,{name:target})[name]
                margin=1 if getattr(self,'supplemental',False) and self.stop_replays() else 0
                if reading.current is not None and reading.total is not None and reading.total-reading.current<=margin:
                    raise ControlChanged('已接近自然结束，观察下一段，不切换停止按钮。')
        def before():
            if fast_pause and time.monotonic()-observed[1]>=known.total-1:
                raise ControlChanged('暂停移动期间接近自然结束，重新观察，不切换停止按钮。')
            if expected=='idle' and getattr(self,'supplemental',False) and self.stop_replays(): raise ReplayFinished()
            latest = self.snapshot(); self.check_page(latest)
            state = glyph_state(latest, target.button)
            if state not in (expected, 'unknown'):
                raise ControlChanged('按下前状态已变化。')
            if scene_difference(image, latest) > 2:
                raise ControlChanged('短听按下前画面变化。')
            if reset:
                from short_listen import reset_control
                # Pointer covers reset glyph here: its location was matched in
                # the clear frame; the rest of the unchanged page is checked.
                if reset_control(image, target) != box:
                    raise ControlChanged('重置图标对应变化。')
        click_box=box
        if expected=='active' and not reset:
            # Keep the pointer to the right of the central pause bars. Its
            # white outline otherwise looks like a play triangle and causes
            # needless pre-press retries. The original control is still
            # checked immediately before pressing.
            x,y,w,h=box
            click_box=(x+w*.72,y+h*.4,w*.12,h*.2)
        self.mouse.click_box(click_box, image.shape, before_press=before, quick=True)
        clicked = time.monotonic()
        self.log('short_preview_control',target=name,action='reset' if reset else 'pause' if expected=='active' else 'play',
                 observed_start_pause=fast_pause)
        self.mouse.move((target.button[0]+target.button[2]*3,
                         target.button[1]-target.button[3]), image.shape, quick=True)
        return clicked

    def quiet_players(self):
        """Pause observed autoplay successors too; never blindly toggle idle."""
        deadline, idle_samples = time.monotonic()+8, 0
        revision=getattr(self.mouse,'interference_count',0)
        states = {}
        dispatched=set()
        while True:
            current_revision=getattr(self.mouse,'interference_count',0)
            if current_revision!=revision:
                revision=current_revision;deadline=time.monotonic()+8;idle_samples=0
                self.log('short_pause_manual_wait_resumed')
            if time.monotonic()>=deadline:break
            image = self.snapshot(); self.check_page(image)
            states = {n:glyph_state(image,t.button) for n,t in self.targets.items()}
            self.log('short_pause_check', states=states)
            active = [n for n,state in states.items() if state == 'active']
            unknown = any(state == 'unknown' for state in states.values())
            if unknown:
                self.status('短听暂停确认：先移开鼠标，重新查看播放图标。')
                self.mouse.move((image.shape[1]*self.rng.uniform(.65,.8), image.shape[0]*.3), image.shape, quick=True)
                self.mouse.wait(.12)
                idle_samples = 0
                continue
            if not active and not unknown:
                idle_samples += 1
                if idle_samples >= 3: return
            else:
                idle_samples = 0
                for name in active:
                    # A successful dispatch with an unchanged active icon is
                    # not permission to toggle again: the remote view may lag.
                    if name in dispatched:continue
                    try:
                        self.preview_control(name, self.targets[name].button, 'active')
                        dispatched.add(name)
                        # OCR, pointer travel and dispatch may consume the
                        # original budget. Observe the result of this one pause
                        # before declaring failure; never toggle it again.
                        deadline=max(deadline,time.monotonic()+2)
                    except ControlChanged as exc:
                        self.log('short_pause_recheck', target=name, reason=str(exc))
                        # An aborted pre-press check leaves the remote pointer
                        # on the button. Clear it before inspecting again.
                        self.mouse.move((image.shape[1]*.72,image.shape[0]*.3),image.shape,quick=True)
            self.mouse.wait(.12)
        self.log('short_pause_unconfirmed', states=states)
        raise PauseUnconfirmed('移开鼠标复查后仍未确认全部暂停，未切换下一段；详情见 short_pause_check 日志。')

    def finish_supplemental_playback(self):
        try:
            self.quiet_players()
            return
        except PauseUnconfirmed:
            # A completed recording/model is still valid. If the optional
            # pause could not be verified, watch natural completion without
            # further toggles, recording, or moving back through the task.
            self.status('评价已生成；补听暂停未确认，正在观察音频自然结束，保留本题结果。')
            self.log('replay_waiting_for_idle')
        self.wait_for_supplemental_idle()

    def wait_for_supplemental_idle(self):
        """An optional preview failure must not replay or invalidate a capture."""
        self.status('补听暂停尚未确认，保留评价并观察音频结束；不会再开启补听。')
        readings=getattr(self,'known_readings',{})
        budget=sum((getattr(readings.get(n),'total',None) or 30) for n in self.targets)+5
        deadline=time.monotonic()+budget
        idle_samples=0
        while time.monotonic()<deadline:
            image=self.page_snapshot()
            states={n:glyph_state(image,t.button) for n,t in self.targets.items()}
            idle_samples=idle_samples+1 if all(s in ('idle','locked') for s in states.values()) else 0
            if idle_samples>=3:
                self.log('replay_idle_confirmed',states=states)
                return
            getattr(self.mouse,'wait_observation',self.mouse.wait)(.2)
        raise PauseUnconfirmed('补听结束仍未确认，保留本题录音和评价，等待重新核对播放器。')

    def opening_previews(self):
        previous=getattr(self,'supplemental',False)
        self.supplemental=True
        try:
            if not self.stop_replays(): self._opening_previews()
        finally:
            self.supplemental=previous

    def preview_wait(self,seconds):
        """Optional listening yields promptly to a completed model."""
        deadline=time.monotonic()+seconds
        while True:
            if self.stop_replays():raise ReplayFinished()
            remaining=deadline-time.monotonic()
            if remaining<=0:return
            self.mouse.wait(min(.05,remaining))

    def _opening_previews(self):
        from short_listen import choose_duration, reset_control
        self.log('short_listen_start')
        self.quiet_players()
        first = list(self.settings.player_order)
        previous = None
        for index in range(self.settings.short_count):
            if self.stop_replays(): break
            name = first[index] if index < len(first) else self.rng.choice([n for n in first if n != previous])
            previous = name
            known = self.known_readings.get(name)
            duration = choose_duration(known.total, self.settings.short_min, self.settings.short_max, self.rng) if known and known.total else None
            if duration is None:
                self.log('short_listen_skipped', target=name, reason='音频过短或时长未知，无法满足短听下限并留出暂停余量')
                continue
            self.status(f'开头短听 {index+1}/{self.settings.short_count}：{name}，目标约 {duration:.2f} 秒。')
            image = self.snapshot(); self.check_page(image)
            box = reset_control(image, self.targets[name])
            if box is None:
                self.log('short_listen_skipped', target=name, reason='未确认圆圈重置图标，不猜坐标')
                continue
            try:
                self.preview_control(name, box, 'idle', reset=True)
                deadline, zero = time.monotonic()+3, False
                while time.monotonic() < deadline:
                    image = self.snapshot(); self.check_page(image)
                    reading = read_players(self.detector, image, {name:self.targets[name]})[name]
                    if reading.state == 'active':
                        self.quiet_players()
                        break
                    if reading.state == 'idle' and reading.current == 0:
                        zero = True; break
                    self.preview_wait(.08)
                if not zero:
                    self.log('short_listen_skipped', target=name, reason='重置后未确认停止且归零')
                    continue
                clicked = self.preview_control(name, self.targets[name].button, 'idle')
                began = None
                deadline = clicked+3
                while time.monotonic() < deadline:
                    image = self.snapshot(); self.check_page(image)
                    if glyph_state(image, self.targets[name].button) == 'active':
                        began = time.monotonic()
                        self.preview_active_since=(name,began)
                        break
                    self.preview_wait(.04)
                if began is not None:
                    # Count the listening budget from observed start, so a
                    # delayed remote start does not consume the whole preview.
                    self.preview_wait(max(0, began+duration-time.monotonic()-.15))
                self.quiet_players()
                ended = time.monotonic()
                self.log('short_listen_completed', target=name, requested_seconds=duration,
                         start_confirm_delay=None if began is None else began-clicked,
                         click_to_all_idle_seconds=ended-clicked,
                         note='画面确认延迟，非真实音频延迟或精确音节长度')
            except ReplayFinished:
                self.log('short_listen_interrupted_by_model',target=name)
                break
            except ControlChanged as exc:
                self.log('short_listen_recheck', target=name, reason=str(exc))
                self.quiet_players()
            if self.stop_replays():break
            try:self.preview_wait(self.rng.uniform(.2, .65))
            except ReplayFinished:break
        self.quiet_players()
        self.log('short_listen_end')

    def stop_replays(self):
        return False

    def replay_count(self):
        return self.rng.randint(self.settings.replay_min,self.settings.replay_max)

    def replay_rounds(self):
        count = self.replay_count()
        self.log('replay_plan', count=count)
        self.supplemental = True
        try:
            for i in range(count):
                if self.stop_replays(): break
                name = self.settings.player_order[0] if i == 0 else self.rng.choice(('A', 'B'))
                pause = self.settings.after_b_pause if i == 0 else self.rng.uniform(self.settings.pause_min, self.settings.pause_max)
                self.log('replay_wait', target=name, seconds=pause)
                deadline = time.monotonic() + pause
                while time.monotonic() < deadline:
                    if self.stop_replays(): raise ReplayFinished()
                    self.mouse.wait(min(.1, max(0, deadline-time.monotonic())))
                if self.stop_replays(): break
                self.status(f'额外重听 {i+1}/{count}：{name}')
                self.log('replay_start', index=i+1, count=count, target=name)
                self.click(name, fast=True)
                # Finish any already-started autoplay; do not click pause on
                # model completion or interrupt the recorded first round.
                self.settle_and_follow(name)
                self.log('replay_completed', index=i+1, target=name)
        except ReplayFinished:
            pass
        finally:
            self.supplemental = False

    def on_first_round_complete(self):
        pass

    def confirm_unlocked_players(self):
        self.identify()
        if self.locked_start:raise RuntimeError('首轮完成后仍显示锁定，未重播。')

    def on_players_ready(self):
        """Prepare integrations only after the page and timers are verified."""
        pass

    def locate_first_round(self):
        retries=2 if getattr(self,'automatic_recovery',False) else 0
        for attempt in range(retries+1):
            try:
                image,readings=self.identify()
                return self.confirm_initial_timers(image,readings)
            except LocationUnconfirmed as exc:
                self.log('location_retry',attempt=attempt+1,reason=str(exc),will_retry=attempt<retries)
                if attempt==retries:raise
                self.status(f'播放器尚未确认，重新读取画面并定位（{attempt+1}/{retries}），尚未点击播放。')
                self.mouse.wait(.4)
                self.mode_detected=False

    def confirm_initial_timers(self,image,readings):
        active=any(r.state=='active' for r in readings.values())
        unreadable=[n for n,r in readings.items() if r.total is None and self.targets[n].state!='locked'
                    and not (r.state=='idle' and r.current==0)]
        for attempt in range(3):
            if not unreadable or active:break
            self.status('首次计时未读全，正在重新采样：'+'/'.join(unreadable))
            self.mouse.wait(.4)
            image=self.snapshot();self.check_page(image)
            readings=read_players(self.detector,image,self.targets)
            self.known_readings.update({n:r for n,r in readings.items() if r.total is not None})
            active=any(r.state=='active' for r in readings.values())
            unreadable=[n for n,r in readings.items() if self.known_readings.get(n,Reading('unknown')).total is None
                        and self.targets[n].state!='locked' and not (r.state=='idle' and r.current==0)]
        if unreadable and not active:
            raise LocationUnconfirmed('无法可靠读取 '+'/'.join(unreadable)+' 的计时，未点击；已尝试重新读取和定位。请放大向日葵中的计时文字。')
        return image,readings

    def capture_recovery_identity(self,image):
        if not getattr(self,'automatic_recovery',False):return
        from audio_lab.task_context import waveform_profiles
        from rating_reader import question_marker
        self.recovery_identity={
            'waveforms':waveform_profiles(image,self.targets,self.settings.player_order),
            'marker':question_marker(getattr(self.detector,'last_task_lines',[]))}

    def verify_recovery_identity(self):
        # Do not re-identify over the old reference: a new task must never
        # inherit its progress or be clicked as part of this recovery.
        import numpy as np
        from audio_lab.task_context import waveform_profiles
        from rating_reader import question_marker
        image=self.snapshot();self.check_page(image)
        proof=getattr(self,'recovery_identity',None)
        if not proof:raise RuntimeError('缺少原题身份依据，未自动重播。')
        targets,_,_=self.detector.detect(image)
        from dataclasses import replace
        if any(name not in targets or not stable_target(replace(old,state=targets[name].state),targets[name])
               for name,old in self.targets.items()):
            raise RuntimeError('恢复前播放器位置尚未确认，未自动重播。')
        marker=question_marker(getattr(self.detector,'last_task_lines',[]))
        if proof['marker'] and marker!=proof['marker']:
            raise RuntimeError('恢复前题目编号变化或未读清，未自动重播。')
        profiles=waveform_profiles(image,targets,self.settings.player_order)
        for name,before in proof['waveforms'].items():
            correlation=float(np.corrcoef(before,profiles[name])[0,1]) if np.std(before)>0 and np.std(profiles[name])>0 else float('nan')
            if not np.isfinite(correlation) or correlation<.85:
                raise RuntimeError(f'恢复前 {name} 音频波形未通过同题核对，未自动重播。')
        self.log('recovery_identity_verified',marker=marker)

    def on_first_round_retry(self,attempt,reason):
        pass

    def wait_stalled_playback(self):
        from playback import Reading, CaptureRepairFailed
        baseline={n:Reading(**r) for n,r in self.last_readings.items() if r['state']=='active'}
        deadline=time.monotonic()+12
        self.status('播放进度无更新，先只读等待画面恢复；暂不发送暂停或重播点击。')
        self.log('playback_stall_wait',readings={n:asdict(r) for n,r in baseline.items()})
        while time.monotonic()<deadline:
            image=self.page_snapshot()
            current=read_players(self.detector,image,self.targets)
            for name,before in baseline.items():
                after=current.get(name)
                if (after and after.total is not None and after.current is not None
                        and (before.total is None or after.total==before.total)
                        and (before.current is None or after.current>before.current)
                        and after.state in ('idle','active')):
                    self.log('playback_stall_recovered',target=name,reading=asdict(after))
                    return
            self.mouse.wait_observation(.35)
        cv2.imwrite(str(self.directory/'playback_stall_unresponsive.png'),self.last_image)
        detail='；'.join(f'{n} {r.current}/{r.total}秒' for n,r in baseline.items())
        raise CaptureRepairFailed('无法确认播放进度：计时未读清或画面未更新（'+detail+'），只读恢复等待已耗尽；'
                                  '未发送暂停或重播点击，原始录音已保留。请检查远程连接和播放页面。')

    def validate_first_round(self):
        pass

    def confirmed_first_round(self,readings):
        retries=max(0,1-getattr(self,'capture_replays_used',0)) if getattr(self,'automatic_recovery',False) else 0
        for attempt in range(retries+1):
            try:
                self.prepare_first_round(readings)
                self.play_first_round(readings)
                self.validate_first_round()
                return
            except PlaybackEvidenceError as exc:
                from playback import PlaybackStalled
                if (getattr(self,'automatic_recovery',False) and str(exc).startswith('B:')
                        and callable(getattr(self,'repair_b_capture',None))):
                    self.stop_audio()
                    if self.repair_b_capture(str(exc)):
                        self.capture_validation_failure=None
                        self.log('capture_validation_passed',repaired_player='B',during_playback=True)
                        return
                if isinstance(exc,PlaybackDidNotStart):
                    from playback import CaptureRepairFailed
                    self.log('play_start_exhausted',reason=str(exc),full_replay_started=False,recording_preserved=True)
                    raise CaptureRepairFailed('播放启动核对已耗尽：'+str(exc)+' 未开始完整重录，原始资料已保留。') from exc
                if isinstance(exc,PlaybackStalled):
                    self.wait_stalled_playback()
                self.log('first_round_retry',attempt=attempt+1,reason=str(exc),will_retry=attempt<retries)
                if attempt==retries:
                    self.status('首轮自动恢复次数已用完：'+str(exc))
                    raise
                self.status('首轮证据不完整，正在核对原题；确认后复位并从头完整重播一次。')
                self.verify_recovery_identity()
                self.quiet_players()
                self.verify_recovery_identity()
                _,readings=self.observe_players()
                self.prepare_first_round(readings,force=True)
                # Check that replay is actually possible before archiving the
                # current PCM or spending the one full-recording retry.
                self.capture_replays_used=getattr(self,'capture_replays_used',0)+1
                self.on_first_round_retry(attempt+1,str(exc))
                _,readings=self.observe_players()

    def start_and_wait(self,name,expected):
        retries=2 if getattr(self,'automatic_recovery',False) else 0
        for attempt in range(retries+1):
            if attempt==0:
                from evaluation_validation import prepare_live_tracker_probe
                prepare_live_tracker_probe(self,expected)
            self.click(name,fast=True)
            self.pending_play_start=name
            try:
                return self.await_chain(expected)
            except PlaybackDidNotStart as exc:
                if attempt==retries:raise
                # Always observe after waiting for manual input to settle.
                # A delayed start is followed; it must never be toggled off.
                _,fresh=self.observe_players()
                if any(r.state=='active' for r in fresh.values()):
                    self.pending_play_start=None
                    return self.await_chain(expected,fresh)
                if any(r.state not in ('idle','locked') for r in fresh.values()) or fresh[name].state!='idle' or fresh[name].current not in (0,fresh[name].total) or fresh[name].total is None:
                    raise PlaybackEvidenceError('补点前未确认停止状态和起点，改为核对后完整重播。') from exc
                self.log('play_start_retry',target=name,attempt=attempt+1,reason=str(exc))
                self.status(f'{name} 未开始播放，状态已重新确认，补点播放（{attempt+1}/{retries}）。')
            finally:self.pending_play_start=None

    def prepare_first_round(self,readings,force=False):
        # A prior pause can leave any player halfway through. Playback resumes
        # that position; reset it before recording a fresh full round.
        if any(r.state=='active' for r in readings.values()):return
        from short_listen import reset_control
        for name in self.settings.player_order:
            reading=readings[name]
            # An unreadable idle timer is not proof of zero. Resolve it before
            # playing, rather than spending a full round on unusable evidence.
            for attempt in range(2):
                if reading.state!='idle' or (reading.current is not None and
                        not has_zero_duration(self.detector,name)):break
                self.parked(self.snapshot(),self.targets[name])
                _,fresh=self.observe_players()
                readings.update(fresh)
                reading=readings[name]
            if reading.state=='idle' and has_zero_duration(self.detector,name):
                from playback import MediaDurationUnavailable
                raise MediaDurationUnavailable(f'{name} 网页连续显示 0:00 / 0:00，媒体时长未就绪；'
                    '未开始完整重录，原始录音已保留。请检查网页媒体加载状态。')
            if reading.state=='idle' and (reading.current is None or reading.total is None and reading.current!=0):
                raise RuntimeError(f'{name} 开始前未读清起点和总时长，未开始首轮；请保持播放器可见。')
            # A completed player restarts naturally on Play. Its reset icon
            # need not clear the displayed completed timer; only a paused
            # position inside the clip requires an explicit reset.
            if reading.state!='idle' or reading.total is None or not 0<(reading.current or 0)<reading.total:continue
            image=self.snapshot();self.check_page(image)
            box=reset_control(image,self.targets[name])
            if box is None:raise RuntimeError(f'{name} 停在中途但未看清重置图标，未开始首轮。')
            self.preview_control(name,box,'idle',reset=True)
            self.parked(image,self.targets[name])
            # Two OCR observations can exceed three seconds on a compressed
            # remote page. Keep two confirmations and a hard bounded window.
            deadline=time.monotonic()+10
            confirmed=0
            while time.monotonic()<deadline:
                _,fresh=self.observe_players()
                value=fresh[name]
                confirmed=confirmed+1 if value.state=='idle' and value.current==0 and value.total==reading.total else 0
                if confirmed>=2:
                    readings.update(fresh)
                    self.log('first_round_reset',target=name,previous_current=reading.current)
                    break
                self.mouse.wait(.1)
            else:raise RuntimeError(f'{name} 未确认回到开头，未开始首轮。')

    def play_first_round(self, readings):
        order=self.settings.player_order
        active=[name for name,reading in readings.items() if reading.state=='active']
        if active:
            # Identification and recorder setup take time. Their original
            # active player may already have ended or advanced to a successor.
            # This partial playback is not first-round evidence: pause the
            # currently observed controls, reset partial positions, then start
            # a new complete round after recording is ready. Never relax the
            # strict tracker for the fresh round or relabel old observations.
            self.status('启动时页面已在播放，先暂停并复位，再从头完整播放本题。')
            self.log('startup_playback_reset',readings={n:asdict(r) for n,r in readings.items()})
            self.quiet_players()
            _,readings=self.observe_players()
            if any(r.state=='active' for r in readings.values()):
                raise RuntimeError('启动时未确认原有播放已暂停，未开始首轮。')
            self.prepare_first_round(readings)
        if order==('A','B'):
            # Do not assume this page autoplays B. Await A alone, then inspect
            # whether B has started or needs a verified click after unlocking.
            self.start_and_wait('A',('A',))
            if getattr(self,'first_round_successor',None) is not None and self.first_round_successor.started:
                # B was genuinely observed on the final A frames. Continue
                # that same clock, without a slow full scan or a new tracker.
                self.await_chain(('B',))
                return
            _, fresh=self.observe_players()
            if fresh['B'].state=='active':
                self.await_chain(('B',),fresh)
            elif fresh['B'].current==fresh['B'].total and fresh['B'].total is not None:
                # A very short B may have already finished between observations.
                # Restart it rather than assuming it was captured completely.
                self.start_and_wait('B',('B',))
            else:
                self.start_and_wait('B',('B',))
            return
        self.start_and_wait(order[0],order)

    def run(self):
        try:
            self.status('自动流程开始：录音和分析持续运行，鼠标点击等待焦点。' if getattr(self,'observation_only_playback',False)
                        else '连续流程开始：移动鼠标／切换窗口／Esc 会暂停。')
            image = self.snapshot()
            self.parked(image)
            image, readings = self.locate_first_round()
            self.capture_recovery_identity(image)
            self.on_players_ready()
            # Recorder initialization may span an autoplay transition. Read
            # the actual current frame instead of using identification-time
            # readings to choose where the first recorded round should start.
            _,readings=self.observe_players()
            self.log('recording_start_readings',readings={n:asdict(r) for n,r in readings.items()})
            self.confirmed_first_round(readings)
            self.on_first_round_complete()
            if self.locked_start:
                self.status('首轮播放完成，重新确认播放器已经解锁。')
                self.confirm_unlocked_players()
            self.replay_rounds()
            if self.settings.short_enabled:
                self.opening_previews()
            if self.settings.scroll_after:
                self.log('rating_scroll_start')
                self.inspect_ratings()
            else:
                self.status('本轮完成：重听已结束，按设置保留音频区，不下滚。')
            self.log('session_end')
        except Exception as exc:
            self.log('session_stopped', reason=str(exc), last_readings=self.last_readings)
            if self.last_image is not None:
                cv2.imwrite(str(self.directory/'stopped.png'), self.last_image)
            raise
