"""Stop only the verified Outlier session timer; never start or resume tasking."""
import re
import time
import threading
from pathlib import Path
import numpy as np
from fault_policy import TIMER_PROCESS_SECONDS


def label(text):return re.sub('[^a-z]','',text.lower())


def outlier_title(text):
    # Compressed Chrome tabs can turn the e into c. Keep this bounded to
    # the exact title token; page identity and pre-press rechecks still gate it.
    return re.match(r'^outli[ec]r(?=$|[^A-Za-z])',text,re.I) is not None


def read_timer_retry(engine,image):
    from screen_ocr import timer_text_lines
    from recovery_policy import OCRUnavailable
    try:return timer_text_lines(engine,image)
    except OCRUnavailable:
        # IsolatedOCR has terminated the failed child before returning here.
        # Retry exactly this frame; preserve line/screenshot coordinates.
        return timer_text_lines(engine,image)


def read_timer_portal(engine,image):
    # The active-session card is above session history on the rescue page.
    # Decode that region first; retain full-frame fallback for other layouts.
    height=image.shape[0]
    # The current card can move below 64% of the viewport after scrolling.
    # Its border supplies a pixel-derived region, not a guessed button. Keep
    # address, session heading/ID, the entire card and its confirmation control
    # in ONE OCR pass; session history must not double each rescue read.
    import cv2
    width=image.shape[1]
    contours,_=cv2.findContours(cv2.Canny(image,8,30),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    cards=[cv2.boundingRect(c) for c in contours]
    cards=[(x,y,w,h) for x,y,w,h in cards if width*.6<w<width*.9 and
           height*.18<h<height*.7 and y>height*.16 and x>0 and x+w<width-1 and y+h<height-1]
    if len(cards)==1:
        x,y,w,h=cards[0]
        focused=np.full_like(image,255)
        focused[:round(height*.12)]=image[:round(height*.12)]
        top=max(round(height*.12),y-100)
        focused[top:min(height,y+h+12),max(0,x-12):min(width,x+w+12)]=image[top:min(height,y+h+12),max(0,x-12):min(width,x+w+12)]
        lines=read_timer_retry(engine,focused)
        page=timer_page(lines,height)
        if page['verified'] and (page['stop'] or page['stopped']):return lines
        if evaluation_address(lines,height) is not None:return lines
    lines=read_timer_retry(engine,image[:max(1,round(height*.64))])
    page=timer_page(lines,height)
    if page['verified'] and (page['stop'] or page['stopped']):return lines
    # While the tab switch is still loading, the evaluation address is enough
    # to keep waiting. Decoding its transcript cannot identify a timer button.
    if evaluation_address(lines,height) is not None:return lines
    return read_timer_retry(engine,image)


def bounds(line):
    q=np.asarray(line[0]);x,y=q.min(axis=0);r,b=q.max(axis=0)
    return tuple(map(int,(x,y,r-x,b-y)))


def timer_page(lines,height):
    text=' '.join(text for _,text,score in lines if score>=.75).lower()
    addresses=[re.sub(r'\s+','',text.lower()) for q,text,score in lines
               if score>=.75 and bounds((q,text,score))[1]<height*.16]
    host=any(re.search(r'(?<![a-z0-9_.-])app\.outlier\.ai/(?:en/)?expert/tasks(?:[/?#]|$)',address)
             for address in addresses)
    markers=any(value in label(text) for value in ('yourcurrentsession','yourpastsessions','yourtimerhasbeenrecordedsuccessfully'))
    buttons=[bounds(row) for row in lines if row[2]>=.85 and label(row[1])=='stoptimer']
    stopped=('yourtimerhasbeenrecordedsuccessfully' in label(text) and
             any(label(row[1])=='continuetasking' for row in lines if row[2]>=.85) and not buttons)
    sessions=re.findall(r'(?<![a-f0-9])[a-f0-9]{24}(?![a-f0-9])',text)
    return {'verified':host and markers,'stop':buttons[0] if len(buttons)==1 else None,
            'stopped':host and stopped,'session_id':sessions[0] if len(set(sessions))==1 else None,
            'search_up':'yourpastsessions' in label(text) and 'yourcurrentsession' not in label(text)}


def outlier_tab(lines,height):
    candidates=[bounds(row) for row in lines if row[2]>=.8 and bounds(row)[1]<height*.09 and
                outlier_title(row[1])]
    # Chrome's hover preview repeats the title underneath the real tab. Only
    # the topmost title row belongs to the tab strip; peers still stay ambiguous.
    if candidates:
        top=min(box[1] for box in candidates)
        candidates=[box for box in candidates if abs(box[1]-top)<=max(4,box[3]*.4)]
    if len(candidates)!=1:return None
    x,y,w,h=candidates[0]
    # Anchor on the name at the left of the tab. The running timer changes
    # the OCR text box width every second and is not part of tab identity.
    return (x,y,min(w,round(h*3.5)),h)


def same_tab_anchor(first,second):
    if first is None or second is None:return False
    # OCR height changes also change our derived name width. Width is not identity.
    return (abs(first[0]-second[0])<=max(6,first[3]*.4)
            and abs(first[1]-second[1])<=max(6,first[3]*.4)
            and abs(first[3]-second[3])<=max(5,first[3]*.4))


def evaluation_address(lines,height):
    addresses=[re.sub(r'\s+','',text.lower()) for q,text,score in lines
               if score>=.85 and bounds((q,text,score))[1]<height*.16
               and re.match(r'^multimango\.com/tasks/',re.sub(r'\s+','',text.lower()))]
    return addresses[0] if len(set(addresses))==1 else None


def outlier_clock(lines,height):
    values=[]
    for row in lines:
        if row[2]<.8 or bounds(row)[1]>=height*.09 or not outlier_title(row[1]):continue
        x,y,w,h=bounds(row)
        peers=[other for other in lines if other is not row and other[2]>=.8
               and abs(bounds(other)[1]-y)<=max(4,h*.4)
               and x+w-4<=bounds(other)[0]<=x+w+h*2]
        # OCR sometimes emits the title and its adjacent timer as two boxes.
        # Bind only a clock on this same observed tab row, never body/history.
        text=row[1]+' '+' '.join(other[1] for other in peers)
        matches=re.findall(r'(\d{1,2}):(\d{2}):(\d{2})',text)
        match=matches[0] if len(matches)==1 else None
        if match:
            h,m,s=map(int,match)
            if m<60 and s<60:values.append(h*3600+m*60+s)
    return values[0] if len(values)==1 else None


def tab_press_box(tab):
    """Lower title padding in the observed browser tab, clear of its glyphs."""
    x,y,w,h=tab
    return (x,y+h+1,w,2)


def stop_press_box(image,text_box):
    """Use observed orange button padding, leaving Stop Timer readable."""
    import cv2
    x,y,w,h=text_box
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=((hsv[:,:,0]<28)&(hsv[:,:,1]>100)&(hsv[:,:,2]>120)).astype(np.uint8)*255
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for contour in contours:
        bx,by,bw,bh=cv2.boundingRect(contour)
        if (bx<=x and by<=y and bx+bw>=x+w and by+bh>=y+h
                and h<=bh<=h*3 and w<=bw<=w+h*6 and x-bx>=24):
            candidates.append((bx,by,bw,bh))
    if not candidates:return text_box
    bx,by,bw,bh=min(candidates,key=lambda box:box[2]*box[3])
    return (bx+6,round(by+bh*.3),min(12,x-bx-16),max(2,round(bh*.4)))


def same_stop_target(first,second):
    if first is None or second is None:return False
    x,y,w,h=first;a,b,c,d=second
    tolerance=max(4,h*.25)
    return (abs(x+w/2-a-c/2)<=tolerance and abs(y+h/2-b-d/2)<=tolerance
            and abs(w-c)<=max(8,w*.15) and abs(h-d)<=max(4,h*.25))


class TimerStopper:
    def __init__(self,snapshot,read,mouse,folder,sleep=time.sleep,clock=time.monotonic,read_tab=None):
        self.read_tab=read_tab
        self.snapshot=snapshot;self.read=read;self.mouse=mouse;self.folder=Path(folder)
        self.sleep=sleep;self.clock=clock

    def observe(self):
        image=self.snapshot();lines=self.read(image)
        return image,lines,timer_page(lines,image.shape[0])

    def stop(self, expected_session=None, relocation_used=False):
        import cv2
        self.folder.mkdir(parents=True,exist_ok=True)
        # The evaluation page has no Timer. Read the tab strip first rather
        # than spending the hard rescue deadline decoding its full body.
        if self.read_tab is not None:
            image=self.snapshot();lines=self.read_tab(image)
            page=timer_page(lines,image.shape[0])
        else:image,lines,page=self.observe()
        origin_address=evaluation_address(lines,image.shape[0])
        origin_tab=outlier_tab(lines,image.shape[0])
        if not page['verified']:
            tab=outlier_tab(lines,image.shape[0])
            if not tab:return {'confirmed':False,'reason':'未找到唯一 Outlier 标签页；未点击未知位置'}
            cv2.imwrite(str(self.folder/'before_outlier_tab.png'),image)
            def recheck_tab():
                if self.read_tab is None:
                    current,fresh,_=self.observe()
                else:
                    current=self.snapshot();fresh=self.read_tab(current)
                cv2.imwrite(str(self.folder/'outlier_tab_before_press.png'),current)
                from audio_lab.durable_io import write_json
                write_json(self.folder/'tab_recheck.json',{'before':tab,'after':outlier_tab(fresh,image.shape[0]),
                    'top_lines':[(text,score,bounds((q,text,score))) for q,text,score in fresh if np.asarray(q)[:,1].min()<image.shape[0]*.12]})
                if not same_tab_anchor(tab,outlier_tab(fresh,image.shape[0])):
                    raise RuntimeError('Outlier 标签页已变化')
            # Click the lower padding of the same observed tab title. A cursor
            # on the text itself occludes "Outlier" during the pre-press OCR.
            press=tab_press_box(tab)
            self.mouse.click_box(press,image.shape,before_press=recheck_tab,quick=True)
            from audio_lab.durable_io import write_json
            write_json(self.folder/'tab_click_dispatch.json',{'press_box':press,'returned_after_release':True})
            origin_address=evaluation_address(lines,image.shape[0])
            origin_clock=outlier_clock(lines,image.shape[0])
            image,lines,page=self.observe()
            # Switching a background tab can first expose a loading spinner.
            # Wait for the actual portal; never treat the hover card or a
            # still-visible evaluation page as the timer page.
            deadline=self.clock()+12
            retried_tab=False
            while not page['verified'] and self.clock()<deadline:
                current_clock=outlier_clock(lines,image.shape[0])
                if current_clock is None and self.read_tab is not None:
                    # The portal reader deliberately crops body content. Its
                    # OCR may split the small tab clock; retry the tab strip
                    # itself before concluding that a live view is stalled.
                    tab_lines=self.read_tab(image)
                    if same_tab_anchor(tab,outlier_tab(tab_lines,image.shape[0])):
                        current_clock=outlier_clock(tab_lines,image.shape[0])
                # Retry navigation once only when the SAME evaluation page
                # remains visible and its independent tab clock is advancing.
                # An unresponsive remote view must never cause repeated input.
                if (not retried_tab and origin_address is not None
                        and evaluation_address(lines,image.shape[0])==origin_address
                        and origin_clock is not None and current_clock is not None
                        and 2<=current_clock-origin_clock<=15
                        and same_tab_anchor(tab,outlier_tab(lines,image.shape[0]))):
                    self.mouse.click_box(press,image.shape,before_press=recheck_tab,quick=True)
                    retried_tab=True
                    write_json(self.folder/'tab_retry_dispatch.json',{'press_box':press,
                        'evidence':'same_evaluation_address_and_advancing_outlier_clock'})
                self.sleep(.2);image,lines,page=self.observe()
            cv2.imwrite(str(self.folder/'after_outlier_tab.png'),image)
            write_json(self.folder/'tab_navigation_result.json',{'verified':page['verified'],
                'origin_address':origin_address,'observed_address':evaluation_address(lines,image.shape[0]),
                'origin_clock':origin_clock,'observed_clock':outlier_clock(lines,image.shape[0]),
                'tab_retried':retried_tab})
            if not page['verified']:
                return {'confirmed':False,'clicked':False,'tab_clicked':True,
                    'reason':'Outlier 标签切换未获页面响应，正式计时页面尚未加载确认；未点击 Stop Timer。'
                             '远程画面或连接可能停滞，请人工查看计时页面。'}
        if expected_session is not None and page['session_id']!=expected_session:
            return {'confirmed':False,'clicked':False,'reason':'重新定位后的计时会话不一致；未点击 Stop Timer'}
        for _ in range(5):
            if expected_session is not None and page['session_id']!=expected_session:
                return {'confirmed':False,'clicked':False,'reason':'重新定位后的计时会话不一致；未点击 Stop Timer'}
            if page['stopped']:return self.confirm_stopped(page)
            if page['verified'] and page['stop']:break
            # Only scroll after verifying the expected site and session.
            if not page['verified']:return {'confirmed':False,'reason':'Outlier 计时页面身份未确认'}
            self.mouse.scroll(image.shape,down=not page['search_up'],notches=2)
            image,lines,page=self.observe()
        else:return {'confirmed':False,'reason':'未找到 Stop Timer；未点击其他按钮'}
        cv2.imwrite(str(self.folder/'before_stop_timer.png'),image)
        box=page['stop'];session=page['session_id']
        changed=None
        def recheck_stop():
            nonlocal changed
            current,current_lines,fresh=self.observe()
            cv2.imwrite(str(self.folder/'stop_timer_before_press.png'),current)
            from audio_lab.durable_io import write_json
            write_json(self.folder/'stop_recheck.json',{'before':page,'after':fresh,'press_box':press})
            if not fresh['verified'] or not same_stop_target(box,fresh['stop']) or fresh['session_id']!=session:
                changed=(current,current_lines,fresh)
                raise RuntimeError('计时页面或 Stop Timer 在点击前变化')
        # One press only. A lost acknowledgement is not permission to press again.
        press=stop_press_box(image,box)
        try:self.mouse.click_box(press,image.shape,before_press=recheck_stop,quick=True)
        except Exception as exc:
            dispatched=getattr(self.mouse,'last_click',None)
            clicked=bool(isinstance(dispatched,dict) and
                    tuple(dispatched.get('box',()))==tuple(press) and dispatched.get('mouse_down_sent'))
            # No button press was sent. A return to the SAME known evaluation
            # page permits one fresh navigation, never reuse of a Stop box on
            # that page. The relocated portal must expose the original session.
            if (not clicked and changed is not None and not relocation_used
                    and session is not None and origin_address is not None
                    and evaluation_address(changed[1],changed[0].shape[0])==origin_address
                    and same_tab_anchor(origin_tab,outlier_tab(changed[1],changed[0].shape[0]))):
                from audio_lab.durable_io import write_json
                write_json(self.folder/'stop_relocation.json',{'session_id':session,
                    'reason':'same_evaluation_page_before_mouse_down','old_stop_box_discarded':True})
                return self.stop(expected_session=session,relocation_used=True)
            return {'confirmed':False,'clicked':clicked,
                    'reason':'未完成 Stop Timer 点击：'+str(exc)[:200]}
        from audio_lab.durable_io import write_json
        dispatched=getattr(self.mouse,'last_click',None)
        write_json(self.folder/'stop_click_dispatch.json',{'mouse':dispatched if isinstance(dispatched,dict) else None,
                   'text_box':box,'press_box':press,'returned_after_release':True})
        deadline=self.clock()+12
        retry_page=None;retried=False
        while self.clock()<deadline:
            image,_,fresh=self.observe()
            if fresh['stopped']:
                cv2.imwrite(str(self.folder/'after_stop_timer.png'),image)
                return self.confirm_stopped(fresh)
            # Retry only after two fresh observations of the SAME still-running
            # session. A missing acknowledgement or unknown session is insufficient.
            if (not retried and session is not None and fresh['verified']
                    and fresh['session_id']==session and same_stop_target(box,fresh['stop'])):
                if retry_page is not None and self.clock()-retry_page>=1:
                    try:self.mouse.click_box(press,image.shape,before_press=recheck_stop,quick=True)
                    except Exception as exc:
                        return {'confirmed':False,'clicked':True,'reason':'再次停止未确认：'+str(exc)[:200]}
                    retried=True
                    retry_dispatch=getattr(self.mouse,'last_click',None)
                    write_json(self.folder/'stop_retry_dispatch.json',{
                        'session_id':session,'mouse':retry_dispatch if isinstance(retry_dispatch,dict) else None,
                        'press_box':press,'evidence':'two_fresh_observations_of_same_running_session'})
                elif retry_page is None:retry_page=self.clock()
            else:retry_page=None
            self.sleep(.2)
        return {'confirmed':False,'clicked':True,'reason':'已点击 Stop Timer，但尚未观察到网站停止确认'}

    def confirm_stopped(self,page):
        deadline=self.clock()+4
        while True:
            self.sleep(.2);image,_,second=self.observe()
            if page['stopped'] and second['stopped'] and second['session_id']==page['session_id']:break
            if self.clock()>=deadline:
                return {'confirmed':False,'reason':'停止确认画面尚不稳定'}
            page=second
        import cv2
        cv2.imwrite(str(self.folder/'timer_stopped_verified.png'),image)
        return {'confirmed':True,'reason':'网站连续显示计时已成功记录，且没有 Stop Timer',
                'session_id':page['session_id']}


def acquire_timer_focus(hwnd,api,kernel,position,clock=time.monotonic,sleep=time.sleep):
    """Bounded focus handoff; no synthetic input and no movement of pointer."""
    start=clock();stable=start;last=position();attempts=0
    escape_ready=not bool(api.GetAsyncKeyState(0x1B)&0x8000)
    while clock()-start<6:
        held_escape=bool(api.GetAsyncKeyState(0x1B)&0x8000)
        if not held_escape:escape_ready=True
        if held_escape and escape_ready:
            return {'ready':False,'reason':'escape_pressed','attempts':attempts}
        if api.GetAncestor(api.GetForegroundWindow(),2)==api.GetAncestor(hwnd,2):
            return {'ready':True,'reason':'foreground_verified','attempts':attempts}
        actual=position()
        if actual!=last or (api.GetAsyncKeyState(1)|api.GetAsyncKeyState(2))&0x8000:
            stable=clock()
        last=actual
        if clock()-stable>=1.2 and attempts<3:
            attempts+=1
            foreground=api.GetForegroundWindow()
            thread=api.GetWindowThreadProcessId(foreground,None) if foreground else 0
            own=kernel.GetCurrentThreadId();attached=False
            try:
                if thread and thread!=own:attached=bool(api.AttachThreadInput(own,thread,True))
                api.ShowWindow(hwnd,9)
                api.SetForegroundWindow(hwnd)
            finally:
                if attached:api.AttachThreadInput(own,thread,False)
            stable=clock()
        sleep(.1)
    return {'ready':False,'reason':'foreground_denied' if attempts else 'manual_pointer_busy','attempts':attempts}


def configure_timer_mouse(mouse,folder):
    """Allow a bounded stable-pointer wait; retain its concrete pause reason."""
    from audio_lab.durable_io import write_json
    mouse.context_wait_seconds=6.0
    def record_pause(reason):
        write_json(Path(folder)/'mouse_context_wait.json',{'reason':reason,'time':time.time(),
            'wait_limit_seconds':mouse.context_wait_seconds})
    mouse.on_pause=record_pause


def _stop_remote_timer(hwnd,folder):
    from evaluation_validation import evaluation_only
    if evaluation_only(hwnd):
        return {'confirmed':False,'navigation_blocked':True,'reason':'用户限定 evaluation 实测，未执行跨页面停计时操作。'}
    from assistant import u,windows
    from dynamic_app import grab
    from human_mouse import HumanMouse
    from vision import Detector
    # Bind only to a currently returned KVM remote window, not a recycled handle.
    if not any(number==hwnd and title.upper().startswith('KVM') for number,title in windows()):
        return {'confirmed':False,'reason':'原远程 KVM 窗口不存在或身份变化'}
    event=threading.Event()
    try:
        import ctypes as C
        from ctypes import wintypes as W
        from audio_lab.durable_io import write_json
        kernel=C.WinDLL('kernel32',use_last_error=True)
        u.GetWindowThreadProcessId.argtypes=[W.HWND,C.POINTER(W.DWORD)]
        u.GetWindowThreadProcessId.restype=W.DWORD
        u.AttachThreadInput.argtypes=[W.DWORD,W.DWORD,W.BOOL]
        u.AttachThreadInput.restype=W.BOOL
        focus=acquire_timer_focus(hwnd,u,kernel,HumanMouse.position)
        write_json(Path(folder)/'focus_handoff.json',focus)
        if not focus['ready']:
            return {'confirmed':False,'clicked':False,'focus':focus,
                    'reason':'远程停止未取得焦点：'+focus['reason']+'；未移动鼠标或点击。'}
        from isolated_ocr import IsolatedOCR
        detector=Detector()
        # Rescue owns a dedicated engine and bounded retry, independent of
        # the answer thread's crashed/busy OCR. Retry observations only.
        detector.ocr=IsolatedOCR(timeout=8)
        mouse=HumanMouse(hwnd,event)
        mouse.escape_ready=False
        configure_timer_mouse(mouse,folder)
        # Foreground can be lost during OCR after the initial handoff. Reclaim
        # only after a stable pointer; the same bounded Escape-aware policy applies.
        def reacquire():
            focus=acquire_timer_focus(hwnd,u,kernel,HumanMouse.position)
            write_json(Path(folder)/'focus_rehandoff.json',focus)
        mouse.reacquire_focus=reacquire
        # A pointer left on the tab can hide its name and open Chrome's preview.
        # Clear that hover before the initial OCR; this is a move, never a click.
        initial=grab(hwnd)[0]
        mouse.move((initial.shape[1]*.5,initial.shape[0]*.16),initial.shape,quick=True)
        mouse.wait(.3)
        return TimerStopper(lambda:grab(hwnd)[0],lambda image:read_timer_portal(detector.ocr,image),mouse,folder,
            read_tab=lambda image:read_timer_retry(detector.ocr,image[:max(1,round(image.shape[0]*.12))])).stop()
    except Exception as exc:
        return {'confirmed':False,'reason':'远程停止未确认：'+str(exc)[:300]}
    finally:
        if 'detector' in locals():detector.ocr.close()


def stop_remote_timer(hwnd,folder,timeout=TIMER_PROCESS_SECONDS):
    """Hard wall-clock deadline includes imports, OCR, focus waits and verification."""
    from evaluation_validation import evaluation_only
    if evaluation_only(hwnd):
        return {'confirmed':False,'navigation_blocked':True,
                'reason':'本轮用户限定 evaluation 实测；未切换 Outlier，未操作网页 Timer。'}
    import subprocess
    import sys
    import json
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    result_path=folder/'timer_result.json'
    # A fresh result file prevents stale success from authorizing this attempt.
    result_path.unlink(missing_ok=True)
    if not isinstance(hwnd,int):return {'confirmed':False,'reason':'未记录有效的原远程窗口'}
    process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',str(hwnd),str(folder.resolve())],
        cwd=str(Path(__file__).resolve().parent),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        process.wait(timeout=timeout)
        if process.returncode!=0 or not result_path.exists():
            return {'confirmed':False,'reason':'远程停计时子进程异常退出；网页 Timer 未确认停止'}
        return json.loads(result_path.read_text(encoding='utf-8'))
    except subprocess.TimeoutExpired:
        # Kill only this owned process tree, including its OCR child.
        try:
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,timeout=3,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        finally:
            if process.poll() is None:process.kill()
            process.wait(timeout=3)
        return {'confirmed':False,'reason':f'远程停计时超过{timeout}秒硬时限；网页 Timer 未确认停止'}


if __name__=='__main__':
    import sys
    from audio_lab.durable_io import write_json
    if len(sys.argv)==4 and sys.argv[1]=='--worker':
        from runtime_diagnostics import install
        install('timer')
        write_json(Path(sys.argv[3])/'timer_result.json',_stop_remote_timer(int(sys.argv[2]),Path(sys.argv[3])))
