"""Observe the operator's tasking cycle without clicking or sharing anything."""
import queue
import re
import threading
import time

OBSERVATION_MAX_AGE=15
RUNNING_EVIDENCE_MAX_AGE=30


def same_cycle_question(expected,observed):
    expected,observed=dict(expected or ()),dict(observed or ())
    return bool(expected.get('prompt') and observed.get('prompt')==expected['prompt']
                and ('run' not in expected or observed.get('run')==expected['run']))


def classify(lines,height):
    from remote_timer import timer_page,bounds
    from rating_reader import question_marker
    page=timer_page(lines,height)
    if page['verified']:
        from remote_timer import label
        text=label(' '.join(text for _,text,score in lines if score>=.8))
        active=('screensharingactive' in text and 'idledetectionactive' in text
                and 'pressstoptimer' in text and
                not any(label(text)=='starttimer' for _,text,score in lines if score>=.85))
        return {'kind':'stopped' if page['stopped'] else 'timing' if page['stop'] or active else 'portal',
                'session':page['session_id'],'marker':()}
    headers=[re.sub(r'\s+','',text.lower()) for q,text,score in lines
             if score>=.8 and bounds((q,text,score))[1]<height*.16]
    task=any(re.search(r'(?<![\w.-])multimango\.com/tasks/[a-z0-9_-]+',text) for text in headers)
    timers=[]
    for q,text,score in lines:
        if score<.8 or bounds((q,text,score))[1]>=height*.09:continue
        match=re.match(r'^outlier\b.*?(\d{1,2}):(\d{2}):(\d{2})',text,re.I)
        if match:
            hours,minutes,seconds=map(int,match.groups())
            if minutes<60 and seconds<60:timers.append(hours*3600+minutes*60+seconds)
    return {'kind':'task' if task else 'unknown','session':None,'marker':question_marker(lines),
            'tab_timer':timers[0] if len(timers)==1 else None}


class CycleGate:
    def __init__(self,clock=time.monotonic):
        self.clock=clock;self.phase='waiting';self.session=None
        self.evidence_at=None;self.timing_count=0;self.task_count=0;self.last_session=None
        self.last_marker=None
        self.last_task_timer=None;self.last_task_at=None

    def observe(self,page):
        kind=page['kind'];session=page.get('session');now=self.clock()
        observed=page.get('observed_at',now)
        if kind!='task':self.last_task_timer=None;self.last_task_at=None
        if now-observed>OBSERVATION_MAX_AGE:
            self.timing_count=0;self.task_count=0;self.evidence_at=None
            return None
        if self.phase=='running' and kind in ('timing','stopped','portal'):
            self.phase='pausing';self.evidence_at=None;self.timing_count=0;self.task_count=0
            return 'pause'
        if self.phase in ('starting','running','pausing','blocked'):return None
        if kind=='timing' and session:
            self.timing_count=self.timing_count+1 if session==self.last_session else 1
            self.last_session=session;self.task_count=0
            if self.timing_count>=2:self.session=session;self.evidence_at=observed
        elif kind=='task':
            if self.evidence_at is not None and now-self.evidence_at<=RUNNING_EVIDENCE_MAX_AGE:
                marker=tuple(page.get('marker',()))
                timer=page.get('tab_timer')
                advancing=(isinstance(timer,int) and isinstance(self.last_task_timer,int)
                    and marker==self.last_marker and timer>self.last_task_timer
                    and timer-self.last_task_timer<=max(3,int(now-self.last_task_at)+3))
                self.last_marker=marker
                self.last_task_timer=timer;self.last_task_at=now
                # Portal evidence alone can become stale during a quick manual
                # stop-and-tab switch. Require the Outlier tab counter to be
                # advancing while the TTS page itself is visible as well.
                if advancing:self.phase='starting';return 'start'
            else:self.task_count=0
        else:
            self.task_count=0
            if kind in ('stopped','portal'):
                self.evidence_at=None;self.timing_count=0;self.last_session=None
        return None

    def paused(self):
        self.phase='waiting';self.evidence_at=None;self.timing_count=0;self.task_count=0
        self.last_task_timer=None;self.last_task_at=None


class CycleObserver:
    def __init__(self,hwnd,events):
        self.hwnd=hwnd;self.events=events;self.closed=threading.Event()
        self.heartbeat=time.monotonic()
        self.last_page=None
        self.thread=threading.Thread(target=self.run,daemon=True)

    def start(self):self.thread.start()
    def close(self):self.closed.set()

    def post(self,kind,value):
        try:self.events.put_nowait((kind,value))
        except queue.Full:
            try:self.events.get_nowait()
            except queue.Empty:pass
            self.events.put_nowait((kind,value))

    def run(self):
        from dynamic_app import grab
        from isolated_ocr import IsolatedOCR
        from screen_ocr import ui_text_lines
        from recovery_policy import OCRUnavailable
        engine=IsolatedOCR();failures=0
        try:
            while not self.closed.is_set():
                self.heartbeat=time.monotonic()
                try:
                    # This is read-only. A visible, unoccluded remote window
                    # remains observable while the operator replies in chat.
                    # grab still checks every occlusion probe and window identity.
                    observed=time.monotonic()
                    image=grab(self.hwnd)[0];height=image.shape[0]
                    top=image[:max(1,int(height*.3))]
                    lines=ui_text_lines(engine,top,max_aspect=100)
                    # The header tells us which site is visible. Only the
                    # verified Outlier portal needs a full-page timer read.
                    header=' '.join(text for _,text,score in lines if score>=.75).lower()
                    if 'outlier.ai/' in header:
                        lines=ui_text_lines(engine,image,max_aspect=100)
                    page=classify(lines,height);failures=0
                    page['observed_at']=observed
                    self.last_page=page
                    self.post('page',page)
                except OCRUnavailable as exc:
                    failures+=1
                    if failures>=3:
                        self.post('error','开工/停工联动 OCR 连续失败，已停止自动接续：'+str(exc))
                        return
                except RuntimeError:
                    # Occlusion, focus changes and reconnects are not evidence
                    # that the operator has started or stopped the timer.
                    pass
                except Exception as exc:
                    self.post('error','开工/停工观察异常：'+str(exc))
                    return
                self.closed.wait(.5)
        finally:engine.close()
