"""Cancelable smooth Windows input with manual takeover detection."""
import ctypes as C
import math
import random
import time
import threading
from assistant import u, W, client

u.GetCursorPos.argtypes = [C.POINTER(W.POINT)]
u.GetAsyncKeyState.argtypes = [C.c_int]


class Cancelled(RuntimeError):
    pass


def english_typing_plan(text,rng,*,quick=False):
    """Readable word-paced typing, without altering the requested text."""
    if quick:
        # Fixed key delivery spacing, not simulated human word/punctuation pace.
        return 0,[(.005,.010) for _ in text]
    pace=rng.uniform(.28,.36)
    plan=[]
    for char in text:
        hold=rng.uniform(.045,.09)
        after=pace*rng.uniform(.8,1.25)
        if char==' ':
            after+=rng.uniform(.12,.20)
            if rng.random()<.15:after+=rng.uniform(.18,.36)
            pace=rng.uniform(.28,.36)
        elif char in ',;:':after+=rng.uniform(.22,.40)
        elif char in '.!?':after+=rng.uniform(.60,.85)
        plan.append((hold,after))
    return rng.uniform(.4,.8),plan


def smooth_path(start, end, steps, bend, easing='smooth', sway=0):
    dx, dy = end[0]-start[0], end[1]-start[1]
    length = max(1, math.hypot(dx, dy))
    normal = (-dy/length, dx/length)
    result = []
    for i in range(1, steps+1):
        t = i/steps
        s = (t*t*t*(10-15*t+6*t*t) if easing=='gentle' else
             (1-math.cos(math.pi*t))/2 if easing=='cosine' else t*t*(3-2*t))
        curve = bend*math.sin(math.pi*s)+sway*math.sin(2*math.pi*s)
        result.append((round(start[0]+dx*s+normal[0]*curve), round(start[1]+dy*s+normal[1]*curve)))
    return result


def safe_click_point(box, rng):
    # Central 52% stays inside even a circular play control at every corner.
    # Avoid the tiny old +/-10% cluster while keeping borders untouched.
    x,y,w,h=box
    return (x+w*rng.uniform(.24,.76), y+h*rng.uniform(.24,.76))


class HumanMouse:
    def __init__(self, hwnd, event, rng=None):
        self.hwnd, self.event = hwnd, event
        self.rng = rng or random.Random()
        self.geometry = client(hwnd)
        self.expected = self.position()
        self.on_pause = None
        self.interference_count = 0
        self.gaze_lock=threading.RLock()

    @staticmethod
    def position():
        point = W.POINT()
        if not u.GetCursorPos(C.byref(point)): raise RuntimeError('无法读取鼠标位置。')
        return point.x, point.y

    def check_context(self, require_focus=True):
        from worker_watch import pulse
        pulse('mouse_context_check')
        if self.event.is_set() or self.escape_requested():
            self.event.set()
            raise Cancelled('已停止（停止按钮或 Esc）。')
        if require_focus and u.GetAncestor(u.GetForegroundWindow(), 2) != u.GetAncestor(self.hwnd, 2):
            raise Cancelled('所选向日葵窗口失去键盘鼠标焦点；音频可能继续播放，但助手已停止自动操作。请返回向日葵后重新开始。')
        if client(self.hwnd) != self.geometry:
            raise Cancelled('窗口移动或缩放，自动流程已暂停，请重新开始。')

    def escape_requested(self):
        held=bool(u.GetAsyncKeyState(0x1B)&0x8000)
        # Timer cleanup starts after Esc stopped the answer worker. Ignore only
        # that held key until its release; a subsequent Esc still cancels input.
        if not getattr(self,'escape_ready',True):
            if not held:self.escape_ready=True
            return False
        return held

    def check_observation(self):
        """Read-only playback polling must never wait for manual pointer use."""
        self.check_context(require_focus=False)
        lock=getattr(self,'gaze_lock',None)
        if lock:
            with lock:actual=self.position();expected=self.expected
        else:actual=self.position();expected=self.expected
        held=bool((u.GetAsyncKeyState(0x01)|u.GetAsyncKeyState(0x02))&0x8000)
        interfered=math.dist(actual,expected)>7 or held
        if interfered and not getattr(self,'observation_interfered',False):
            callback=getattr(self,'on_interference',None)
            if callback:callback(expected=self.expected,actual=actual,held=held,observation_continues=True)
            if self.on_pause:self.on_pause('检测到人工鼠标操作：继续录音和播放观察，自动点击等待停稳后再进行。')
        self.observation_interfered=interfered
        return interfered

    def wait_observation(self,seconds):
        deadline=time.monotonic()+seconds
        while True:
            self.check_observation()
            remaining=deadline-time.monotonic()
            if remaining<=0:return
            self.event.wait(min(.04,remaining))

    def check(self):
        limit=getattr(self,'context_wait_seconds',None)
        wait_started=time.monotonic() if limit is not None else None
        next_reacquire=0
        idle_delay=getattr(self,'reacquire_idle_seconds',0)
        idle_position=self.position() if idle_delay else None
        idle_since=time.monotonic() if idle_delay else 0
        def bounded_context_wait():
            nonlocal next_reacquire,idle_position,idle_since
            if limit is not None and time.monotonic()-wait_started>=limit:
                raise Cancelled('远程停止操作无法及时获得焦点或鼠标权限；未继续点击。')
            callback=getattr(self,'reacquire_focus',None)
            if idle_delay:
                current=self.position()
                held=any(u.GetAsyncKeyState(key)&0x8000 for key in range(1,256))
                if current!=idle_position or held:idle_since=time.monotonic()
                idle_position=current
                if time.monotonic()-idle_since<idle_delay:return
            if (callable(callback) and time.monotonic()>=next_reacquire and
                    u.GetAncestor(u.GetForegroundWindow(),2)!=u.GetAncestor(self.hwnd,2)):
                next_reacquire=time.monotonic()+2
                callback()
        self.check_context(require_focus=False)
        focused=u.GetAncestor(u.GetForegroundWindow(),2)==u.GetAncestor(self.hwnd,2)
        resumed=False
        if not focused:
            if self.on_pause:self.on_pause('远程窗口失去焦点：等待输入空闲后自动切回，录音和后台分析继续。'
                if callable(getattr(self,'reacquire_focus',None)) else
                '远程窗口未获得焦点：请点击所选远程窗口标题栏或空白处，再松开鼠标；仅移入鼠标不会激活窗口。此状态不代表已经开始录音或分析。')
            while not focused:
                from worker_watch import pulse
                pulse('focus_wait')
                bounded_context_wait()
                if self.event.wait(.1):raise Cancelled('已停止（停止按钮）。')
                self.check_context(require_focus=False)
                focused=u.GetAncestor(u.GetForegroundWindow(),2)==u.GetAncestor(self.hwnd,2)
            self.expected=self.position()
            self.interference_count=getattr(self,'interference_count',0)+1
            resumed=True
        lock=getattr(self,'gaze_lock',None)
        if lock:
            with lock:actual=self.position();expected=self.expected
        else:actual=self.position();expected=self.expected
        if math.dist(actual, expected) > 7 or (u.GetAsyncKeyState(0x01) | u.GetAsyncKeyState(0x02)) & 0x8000:
            self.interference_count = getattr(self,'interference_count',0)+1
            callback=getattr(self,'on_interference',None)
            if callback:callback(expected=expected,actual=actual,
                held=bool((u.GetAsyncKeyState(0x01)|u.GetAsyncKeyState(0x02))&0x8000))
            if self.on_pause: self.on_pause('你正在使用鼠标，暂停操作；松开并停稳 1.2 秒后继续。')
            stable_since = time.monotonic()
            previous_focus=True
            while True:
                from worker_watch import pulse
                bounded_context_wait()
                if self.event.wait(.05) or self.escape_requested():
                    self.event.set()
                    raise Cancelled('已停止（停止按钮或 Esc）。')
                current = self.position()
                held = (u.GetAsyncKeyState(0x01) | u.GetAsyncKeyState(0x02)) & 0x8000
                focused = u.GetAncestor(u.GetForegroundWindow(), 2) == u.GetAncestor(self.hwnd, 2)
                pulse('manual_input_wait' if focused else 'focus_wait')
                if focused != previous_focus and self.on_pause:
                    self.on_pause('等待向日葵焦点：点击远程窗口标题栏后松开鼠标。' if not focused
                                  else '已返回向日葵：松开鼠标并停稳 1.2 秒后继续。')
                previous_focus=focused
                if not focused:
                    stable_since=time.monotonic()
                    actual=current
                    continue
                if current != actual or held:
                    stable_since = time.monotonic()
                actual = current
                if client(self.hwnd) != self.geometry:
                    raise Cancelled('窗口尺寸或位置变化，请重新定位。')
                if time.monotonic()-stable_since >= 1.2:
                    self.expected = actual
                    self.observation_interfered=False
                    if self.on_pause: self.on_pause('鼠标已停稳，继续核对当前画面。')
                    return True
        return resumed

    def wait(self, seconds):
        deadline = time.monotonic()+seconds
        while True:
            self.check()
            remaining = deadline-time.monotonic()
            if remaining <= 0: return
            self.event.wait(min(.04, remaining))

    def screen_point(self, point, shape):
        x, y, w, h = self.geometry
        return round(x+point[0]/shape[1]*w), round(y+point[1]/shape[0]*h)

    def observation_glide(self,point,shape,now=None):
        """Schedule a smooth cursor path without waiting or changing focus."""
        lock=getattr(self,'gaze_lock',None)
        if lock is not None and not lock.acquire(blocking=False):return False
        try:
            if getattr(self,'action_motion_active',False):return False
            return self._observation_glide_owned(point,shape,now)
        finally:
            if lock is not None:lock.release()

    def _observation_glide_owned(self,point,shape,now=None):
        now=time.monotonic() if now is None else now
        focused=u.GetAncestor(u.GetForegroundWindow(),2)==u.GetAncestor(self.hwnd,2)
        if not focused or self.check_observation():
            self.observation_path=None;return False
        if point is not None:
            end=self.screen_point(point,shape)
            distance=math.dist(self.expected,end)
            side=self.rng.choice((-1,1))
            bend=side*min(36,max(8,distance*.08))
            self.observation_path=(now,self.rng.uniform(1.3,1.9),self.expected,end,bend)
        path=getattr(self,'observation_path',None)
        if not path:return False
        if hasattr(self,'gaze_lock'):
            worker=getattr(self,'gaze_thread',None)
            if not worker or not worker.is_alive():
                self.gaze_thread=threading.Thread(target=self._gaze_worker,daemon=True)
                self.gaze_thread.start()
            return True
        return self._gaze_step(now)

    def _gaze_worker(self):
        while not self.event.wait(.016):
            with self.gaze_lock:
                if not self.observation_path:return
                if (u.GetAncestor(u.GetForegroundWindow(),2)!=u.GetAncestor(self.hwnd,2) or
                        self.check_observation() or client(self.hwnd)!=self.geometry):
                    self.observation_path=None;return
                self._gaze_step(time.monotonic())

    def _gaze_step(self,now):
        path=getattr(self,'observation_path',None)
        if not path:return False
        began,duration,start,end,bend=path
        fraction=min(1,max(0,(now-began)/duration))
        # Reuse the same curve formula, but each playback poll advances it.
        steps=100;index=max(0,min(99,round(fraction*99)))
        target=smooth_path(start,end,steps,bend,easing='gentle',sway=bend*.7)[index]
        x,y,w,h=self.geometry
        target=(min(x+w-3,max(x+2,target[0])),min(y+h-3,max(y+2,target[1])))
        if not u.SetCursorPos(*target):return False
        self.expected=target
        if fraction>=1:self.observation_path=None
        return True

    def move(self, point, shape, slow=False, quick=False):
        from contextlib import nullcontext
        lock=getattr(self,'gaze_lock',None)
        with lock if lock is not None else nullcontext():
            self.observation_path=None
            self.action_motion_active=True
            try:return self._move_owned(point,shape,slow=slow,quick=quick)
            finally:
                self.observation_path=None
                self.action_motion_active=False

    def _move_owned(self,point,shape,slow=False,quick=False):
        self.check()
        self.last_move_at=time.monotonic()
        end = self.screen_point(point, shape)
        distance=math.dist(self.expected,end)
        duration = self.rng.uniform(.85,1.25)+min(.8,distance/1800)
        if slow: duration = self.rng.uniform(1.2,1.7)+min(.8,distance/1800)
        if quick: duration = self.rng.uniform(.6,.85)+min(.55,distance/2400)
        steps = max(12, round(duration*60))
        bend_limit=min(48,distance*.16)
        bend=self.rng.choice((-1,1))*self.rng.uniform(.65,1)*bend_limit
        path = smooth_path(self.expected, end, steps, bend,
                           easing=self.rng.choice(('smooth','gentle','cosine')),sway=bend*.7)
        x,y,w,h=self.geometry
        path=[(min(x+w-3,max(x+2,px)),min(y+h-3,max(y+2,py))) for px,py in path]
        for target in path:
            if self.check():
                return self.move(point, shape, slow=slow, quick=quick)
            if not u.SetCursorPos(*target): raise RuntimeError('鼠标移动失败。')
            self.expected = target
            self.event.wait(duration/steps)
        self.check()

    def click_box(self, box, shape, before_press=None, quick=False):
        from contextlib import nullcontext
        lock=getattr(self,'gaze_lock',None)
        with lock if lock is not None else nullcontext():
            self.observation_path=None
            return self._click_box_owned(box,shape,before_press,quick)

    def _click_box_owned(self, box, shape, before_press=None, quick=False):
        x, y, w, h = box
        point = safe_click_point(box,self.rng)
        self.move(point, shape, quick=quick)
        self.wait(self.rng.uniform(.02, .04) if quick else self.rng.uniform(.12, .32))
        self.check()
        screen = W.POINT(*self.expected)
        if u.GetAncestor(u.WindowFromPoint(screen), 2) != u.GetAncestor(self.hwnd, 2):
            raise Cancelled('点击位置被遮挡，已停止。')
        if before_press: before_press()
        if self.check(): return self.click_box(box, shape, before_press, quick=quick)
        self.last_click={'point':list(point),'box':list(box),'screen_point':list(self.expected),'geometry':list(self.geometry)}
        u.mouse_event(0x0002, 0, 0, 0, 0)
        self.last_click['mouse_down_sent']=True
        self.last_click_at=time.monotonic()
        try:
            # Do not treat our own held button as manual takeover.
            if self.event.wait(self.rng.uniform(.06, .13)):
                raise Cancelled('点击过程已取消。')
        finally:
            u.mouse_event(0x0004, 0, 0, 0, 0)
            self.last_click['mouse_up_sent']=True
            # Allow the queued mouse-up to reach GetAsyncKeyState before the
            # next guard; our own held bit must not trigger a 1.2 s takeover.
            self.event.wait(.02)

    def drag_box(self,start_box,end_box,shape,before_press=None):
        """Drag a verified control; release our held button on every exit."""
        from contextlib import nullcontext
        lock=getattr(self,'gaze_lock',None)
        with lock if lock is not None else nullcontext():
            start=safe_click_point(start_box,self.rng)
            end=safe_click_point(end_box,self.rng)
            self.move(start,shape,quick=True)
            self.check()
            expected_start=self.screen_point(start,shape)
            screen=W.POINT(*self.expected)
            if u.GetAncestor(u.WindowFromPoint(screen),2)!=u.GetAncestor(self.hwnd,2):
                raise Cancelled('拖动起点被遮挡，未按下鼠标。')
            if before_press:before_press()
            if self.check():raise Cancelled('拖动前发生人工接管，未按下鼠标。')
            if math.dist(self.expected,expected_start)>2:
                raise Cancelled('拖动前指针位置变化，未按下鼠标。')
            destination=self.screen_point(end,shape)
            duration=.45;steps=24
            path=smooth_path(self.expected,destination,steps,0,easing='smooth',sway=0)
            self.action_motion_active=True
            self.observation_path=None
            u.mouse_event(0x0002,0,0,0,0)
            try:
                for target in path:
                    # check() treats a held button as manual input. While we
                    # own this press, retain focus/Esc/stop and pointer guards
                    # without classifying our own left button as a takeover.
                    self.check_context()
                    if math.dist(self.position(),self.expected)>7 or u.GetAsyncKeyState(0x02)&0x8000:
                        raise Cancelled('拖动时检测到人工操作，已释放鼠标。')
                    if not u.SetCursorPos(*target):raise Cancelled('拖动时鼠标移动失败。')
                    self.expected=target
                    if self.event.wait(duration/steps):raise Cancelled('拖动已取消。')
            finally:
                u.mouse_event(0x0004,0,0,0,0)
                self.action_motion_active=False
                self.event.wait(.02)

    def type_ascii(self, text, *, replace_owned_text=False, append_owned_tail=False):
        """Send bounded English text as physical key events to the remote app.

        Caller must click and verify an empty field first, then read it back.
        Never change clipboard contents or select/delete existing user text.
        replace_owned_text requires the caller's fresh exact readback of this
        assistant's same-question, hash-bound previous comment.
        """
        from justification_content import MAX_REASON_CHARS
        minimum,maximum=(1,3) if append_owned_tail else (20,MAX_REASON_CHARS)
        if replace_owned_text and append_owned_tail:raise ValueError('补尾与替换不能同时进行。')
        if not isinstance(text,str) or not minimum<=len(text)<=maximum or any(not 32<=ord(c)<=126 for c in text):
            raise ValueError('只允许有界的单行英文理由。')
        with self.gaze_lock:
            self.observation_path=None
            self.check_context()
            epoch=getattr(self,'interference_count',0)
            def input_guard():
                self.check_context()
                if self.check_observation() or getattr(self,'interference_count',0)!=epoch:
                    raise Cancelled('输入时检测到人工操作，保留已填内容，不继续输入。')
            def paced_wait(seconds):
                while seconds>0:
                    input_guard()
                    chunk=min(.04,seconds)
                    if self.event.wait(chunk):raise Cancelled('英文输入已取消，保留已填内容。')
                    seconds-=chunk
            planner=getattr(self,'reason_typing_plan',english_typing_plan)
            lead,plan=planner(text,self.rng,quick=getattr(self,'fast_reason_typing',False) is True)
            paced_wait(lead)
            if append_owned_tail:
                input_guard()
                if any(u.GetAsyncKeyState(key)&0x8000 for key in (0x10,0x11,0x12)):
                    raise Cancelled('修饰键仍按下，未补齐已有评论。')
                try:
                    u.keybd_event(0x11,0,0,0);u.keybd_event(0x23,0,0,0)
                finally:
                    u.keybd_event(0x23,0,2,0);u.keybd_event(0x11,0,2,0)
                paced_wait(.12)
            if replace_owned_text:
                input_guard()
                if any(u.GetAsyncKeyState(key)&0x8000 for key in (0x10,0x11,0x12)):
                    raise Cancelled('修饰键仍按下，未替换已有评论。')
                try:
                    u.keybd_event(0x11,0,0,0);u.keybd_event(0x41,0,0,0)
                finally:
                    u.keybd_event(0x41,0,2,0);u.keybd_event(0x11,0,2,0)
                paced_wait(.12)
            for index,(char,(hold,after)) in enumerate(zip(text,plan)):
                # Remote transport can delay key-up enough to trigger repeat.
                # Opt-in only: retain the original word/punctuation pauses.
                if getattr(self,'release_keys_immediately',False):hold=0
                input_guard()
                if any(u.GetAsyncKeyState(key)&0x8000 for key in (0x10,0x11,0x12)):
                    raise Cancelled('修饰键仍按下，停止英文输入。')
                correction=getattr(self,'reason_char_correction',None)
                if correction is not None and not replace_owned_text and not append_owned_tail:
                    correction(char,index,input_guard,paced_wait)
                    input_guard()
                code=u.VkKeyScanW(ord(char))
                if code==-1 or code&0x600:raise Cancelled('当前键盘布局无法安全输入英文理由。')
                key=code&255;shift=bool(code&0x100)
                if char.isalpha() and u.GetKeyState(0x14)&1:shift=not shift
                if getattr(self,'atomic_key_input',False):
                    from v2_keyboard import press
                    press(key,shift,release_repeats=getattr(self,'atomic_release_repeats',3),
                          release_interval=getattr(self,'atomic_release_interval',.12))
                    paced_wait(after)
                    continue
                try:
                    if shift:u.keybd_event(0x10,0,0,0)
                    u.keybd_event(key,0,0,0)
                    paced_wait(hold)
                finally:
                    u.keybd_event(key,0,2,0)
                    if shift:u.keybd_event(0x10,0,2,0)
                paced_wait(after)
            self.check_context()

    def scroll(self, shape, down=True, notches=2, quick=False, point=None):
        from contextlib import nullcontext
        lock=getattr(self,'gaze_lock',None)
        with lock if lock is not None else nullcontext():
            self.observation_path=None
            return self._scroll_owned(shape,down,notches,quick,point=point) if point is not None else self._scroll_owned(shape,down,notches,quick)

    def _scroll_owned(self, shape, down=True, notches=2, quick=False, point=None):
        target=point if point is not None else (shape[1]*self.rng.uniform(.73,.91),shape[0]*self.rng.uniform(.38,.73))
        if not (0<=target[0]<shape[1] and 0<=target[1]<shape[0]):
            raise ValueError("滚动目标超出当前画面。")
        self.move(target,shape,quick=quick)
        burst=self.rng.randint(2,4)
        for index in range(notches):
            self.check()
            # AweSun can coalesce grouped wheel deltas into one remote notch.
            # Send short, separated notches rather than rescanning a half form.
            u.mouse_event(0x0800, 0, 0, C.c_uint32(-120 if down else 120).value, 0)
            self.wait(self.rng.uniform(.06,.10) if quick else self.rng.uniform(.08, .19))
            if not quick and (index+1)%burst==0 and index+1<notches:self.wait(self.rng.uniform(.22,.55))
        self.wait(self.rng.uniform(.3, .65))
