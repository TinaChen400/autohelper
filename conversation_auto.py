"""Automatic conversation capture, independent audio judging and guarded filling."""
from datetime import datetime
from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import cv2
import numpy as np
from playback import parse_timer
from rating_reader import question_marker, marker_matches

ROOT = Path(__file__).resolve().parent


class ReplayInterference(RuntimeError):
    """The page must be rebound after manual input, without losing analysis."""


class QuestionChanged(RuntimeError):
    """End this question's scope, then rebind within the same active run."""


class RationaleReviewReady(RuntimeError):
    """Resume the same saved question when a new bound review is available."""


class PlayerRecognitionLimit(RuntimeError):
    """A bound question used its two supplementary state/layout scans."""


class PlayerNotVisible(RuntimeError):
    """The existing bounded page navigation could not locate the control."""


class TaskPageUnavailable(RuntimeError):
    """The remote browser currently displays a known non-task page."""


def require_task_page(lines):
    texts=[str(t).lower().replace(' ','') for _,t,score in lines if score>=.75]
    if (any('app.outlier.ai/dashboard' in t for t in texts) or
            {'home','marketplace','earnings','missions'}<=set(texts)):
        raise TaskPageUnavailable('当前显示 Outlier 控制台，未处于 A/B 题目页；已保留资料，未切换标签或点击页面。')


class PlaybackOriginMissed(RuntimeError):
    """The player was first observed running too far past its origin."""


class NativeReferenceReadUnavailable(RuntimeError):
    """Fresh native reference icon/timer evidence could not be verified."""


class AnalysisResultReady(RuntimeError):
    """Optional replay yields immediately to a finished model worker."""


def read_start_identity(detector,image,lines):
    marker=question_marker(lines)
    consensus=getattr(detector,'marker_consensus',None)
    if {'prompt','run'}<=dict(marker).keys() and callable(consensus):
        verified_lines=consensus(image,lines)
        if isinstance(verified_lines,(tuple,list)):
            verified=question_marker(verified_lines)
            if {'prompt','run'}<=dict(verified).keys() and all(len(v)>=5 for _,v in verified):
                anchors=[entry for entry in verified_lines if question_marker([entry])]
                detector.marker_confirmed_anchor=(image.shape,anchors)
                detector.last_marker_lines=verified_lines
                return verified,verified_lines
    # Read both literal hashtag fields at three scales before the broader
    # two-scale rescue. The Nov27 compressed 8 was misread as 0 by page OCR;
    # the existing high-confidence digit reader preserves the actual badge.
    for name in ('badge_digit_consensus','partial_marker_consensus'):
        rescue=getattr(detector,name,None)
        if not callable(rescue):continue
        recovered=rescue(image,lines)
        if isinstance(recovered,(tuple,list)):
            verified=question_marker(recovered)
            if {'prompt','run'}<=dict(verified).keys() and all(len(v)>=5 for _,v in verified):
                anchors=[entry for entry in recovered if question_marker([entry])]
                detector.marker_confirmed_anchor=(image.shape,anchors)
                detector.last_marker_lines=recovered
                return verified,recovered
    reader=getattr(detector,'read_question_marker',None)
    if callable(reader):
        verified=reader(image,fresh=True)
        if isinstance(verified,(tuple,list)) and {'prompt','run'}<=dict(verified).keys():
            refined=getattr(detector,'last_marker_lines',None)
            return verified,(refined if isinstance(refined,(tuple,list))
                             and question_marker(refined)==verified else lines)
    return marker,lines


def player_rows(lines,image=None):
    if image is not None:
        from conversation_ocr import split_joined_lines
        lines=split_joined_lines(lines,image)
    items = []
    for quad, text, score in lines or []:
        if score < .8:
            continue
        q = np.asarray(quad)
        x,y = q.min(axis=0); r,b = q.max(axis=0)
        # The live page's faint Pause glyph is consistently decoded as Payse.
        label=text.strip()
        if re.fullmatch(r'Conversation\s*8',label,re.I):label='Conversation B'
        if re.sub('[^a-z]', '', label.lower()) in ('payse','payre'): label='Pause'
        items.append((label, (int(x),int(y),int(r-x),int(b-y))))
    players = {}
    headings = [(re.sub('[^a-z]', '', text.lower())[-1].upper(), box)
                for text,box in items if re.sub('[^a-z]', '', text.lower()) in ('conversationa', 'conversationb')]
    for name, header in headings:
        x,y,w,h = header
        next_y = min([box[1] for other,box in headings if other!=name and box[1] > y
                      and abs(box[0]-x)<h*3] + [100000])
        buttons = [(text,box) for text,box in items if re.sub('[^a-z]','',text.lower()) in ('play'+name.lower(), 'play', 'replay', 'pause', 'resume')
                   and y+h < box[1] < min(next_y,y+h*9) and abs(box[0]-x) < h*3]
        if len(buttons) != 1:
            continue
        text,button = buttons[0]
        control=re.sub('[^a-z]','',text.lower())
        if control in ('play'+name.lower(),'play','replay'):control='play '+name.lower()
        timers = [(parse_timer(text), box) for text,box in items if parse_timer(text)
                  and box[0] >= button[0]+button[2] and abs(box[1]-button[1]) < h*1.5]
        if len(timers) == 1:
            heard=any(re.sub('[^a-z]','',label.lower())=='heardinfull'
                and box[0]>x+w and abs(box[1]-y)<h*1.5 for label,box in items)
            players[name] = {'name':name, 'button':button, 'header':header, 'control':control,
                             'timer':timers[0][0],'heard_full':heard}
    if image is not None:
        from conversation_reference import reference_rows
        players.update(reference_rows(lines,image))
    return players


def confirmed_playback_start(player,total):
    current,duration=player['timer']
    return duration==total and player['control']=='pause' and 0<=current<=3


def confirmed_from_press(player,total,origin,now):
    if not isinstance(origin,dict) or origin.get('player')!=player['name'] or origin.get('total')!=total:return False
    current,duration=player['timer']
    elapsed=now-origin['monotonic']
    return (duration==total and player['control']=='pause' and 0<=current<=total
            and 0<=elapsed and current<=elapsed+2.25)


def start_listening_button(lines,players,*,minimum_confidence=.9):
    candidates=[]
    for quad,text,score in lines or []:
        if score<minimum_confidence or re.sub('[^a-z]','',text.lower())!='startlistening':continue
        q=np.asarray(quad);x,y=q.min(axis=0);right,bottom=q.max(axis=0)
        if right>x and bottom>y:candidates.append((int(x),int(y),int(right-x),int(bottom-y)))
    if not candidates:return None
    if len(candidates)!=1:raise RuntimeError('首个 Start listening 按钮不唯一，等待人工核对。')
    if 'A' not in players:raise RuntimeError('Start listening 可见，但 A 播放器未完整识别。')
    a=players['A'];box=candidates[0]
    if (box[1]+box[3]>=a['header'][1] or a['timer'][0]!=0
            or a['timer'][1]<=0 or a['control']!='play a'):
        raise RuntimeError('Start listening 与播放器初始状态不一致，未点击。')
    return box


class ConversationAuto:
    def __init__(self, hwnd, detector, event, send, submit=True,recovery_backend=None,offline_replay=False,web_replays=False,allow_candidate_auto_submit=False,background_listening=False):
        from dynamic_app import grab
        from human_mouse import HumanMouse
        self.hwnd,self.detector,self.event,self.send,self.submit = hwnd,detector,event,send,submit
        self.grab = lambda target:grab(target,max_width=2560,max_height=1600)
        self.mouse = HumanMouse(hwnd,event)
        self.folder = ROOT/'artifacts'/'conversation_auto'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.folder.mkdir(parents=True)
        self.mouse.on_pause=self.status
        self.identity = ()
        self.capture = None
        self.current_capture_folder = None
        self.last_player=None
        self.next_model_motion=0
        self.fast_start_poll=True
        self.fast_reference_start=True
        self.auto_rebind_players=True
        self.capture_native_first_pass=True
        self.durations={}
        self.replay_driver=None
        self.replay_revision=None
        self.source_replays_added=False
        self.replay_interrupted=False
        self.replay_error=None
        self.recovery_backend=recovery_backend
        self.offline_replay=offline_replay
        self.background_listening=background_listening
        self.web_replays=web_replays or background_listening
        self.allow_candidate_auto_submit=allow_candidate_auto_submit

    def status(self, text):
        self.send('status',text)
        with (self.folder/'events.jsonl').open('a',encoding='utf-8') as out:
            out.write(json.dumps({'at':datetime.now().astimezone().isoformat(),'status':text},ensure_ascii=False)+'\n')

    def mark_phase(self, phase):
        now=time.monotonic()
        if phase=='identify':
            self.phase_started=self.phase_previous=now
            self.model_elapsed_seconds=None
        elif not hasattr(self,'phase_started'):
            return
        with (self.folder/'phase_timing.jsonl').open('a',encoding='utf-8') as out:
            out.write(json.dumps({'phase':phase,'elapsed_seconds':round(now-self.phase_started,3),
                                  'previous_phase_seconds':round(now-self.phase_previous,3)})+'\n')
        self.phase_previous=now
        self.send('conversation_phase',phase)

    def bind_identity_pixels(self,image,lines):
        quads=[np.asarray(q) for q,text,score in lines if score>=.75 and question_marker([(q,text,score)])]
        if not quads:return
        points=np.concatenate(quads);left,top=np.floor(points.min(axis=0)).astype(int)
        right,bottom=np.ceil(points.max(axis=0)).astype(int)
        self.identity_patch=image[max(0,top-2):bottom+2,max(0,left-2):right+2].copy()
        if isinstance(getattr(self,'folder',None),Path):
            cv2.imwrite(str(self.folder/'bound_identity_pixels.png'),self.identity_patch)

    def same_identity_pixels(self,image,*,patch=None):
        patch=getattr(self,'identity_patch',None) if patch is None else patch
        if patch is None or not patch.size:return False
        if image.shape[0]<patch.shape[0] or image.shape[1]<patch.shape[1]:return False
        scores=cv2.matchTemplate(image,patch,cv2.TM_SQDIFF)
        _,_,location,_=cv2.minMaxLoc(scores)
        x,y=location
        current=image[y:y+patch.shape[0],x:x+patch.shape[1]]
        if np.array_equal(current,patch):return True
        # Remote compression can change edge colors without changing glyphs.
        # Require identical foreground pixels at two thresholds, never repair
        # an OCR digit or accept a similar-looking changed glyph.
        a=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
        b=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY)
        exact=sum(np.count_nonzero(a<t)>20 and np.array_equal(a<t,b<t)
                   for t in (180,200,220))>=2
        if exact:return True
        from player_visual_profiles import same_text_pixels
        changed=np.abs(a.astype(np.int16)-b.astype(np.int16))
        if np.count_nonzero(changed>40)<=8 and same_text_pixels(patch,current):return True
        # The site's badge is gray text: it can have no ink below 120 at all.
        # Bound codec changes and require both gray stroke cores to retain
        # their locations; a changed numeral adds multiple definite strokes.
        return (np.count_nonzero(changed>40)<=20
                and min(np.count_nonzero(a<180),np.count_nonzero(b<180))>=20
                and np.count_nonzero((a<180)&(b>=235))<=2
                and np.count_nonzero((b<180)&(a>=235))<=2)

    def pin_saved_identity_pixels(self,image,observed):
        """Retain a saved identity only when its literal badge glyphs match."""
        source=getattr(self,'resume_source',None)
        if not source:return observed
        try:
            source=Path(source)
            saved=json.loads((source/'identity.json').read_text(encoding='utf-8'))
            old,new=dict(saved),dict(observed)
            if old==new:return observed
            if not {'prompt','run'}<=old.keys() or not {'prompt','run'}<=new.keys():return observed
            changed=[key for key in ('prompt','run') if old[key]!=new[key]]
            from question_identity import one_digit_edit
            if len(changed)!=1 or not one_digit_edit(old[changed[0]],new[changed[0]]):return observed
            badge=source/'bound_identity_pixels.png'
            if not badge.is_file():return observed
            patch=cv2.imread(str(badge))
            if patch is None or not self.same_identity_pixels(image,patch=patch):return observed
            self.resume_identity_pixel_evidence={'observed_ocr':observed,'retained_identity':saved,
                'source':str(source),'basis':'same_bound_badge_pixels_not_digit_substitution'}
            self.status('题号 OCR 读法波动，但原题徽标像素核验一致；复用同题录音与听评。')
            return tuple(tuple(pair) for pair in saved)
        except (OSError,ValueError,TypeError,KeyError):return observed

    def observe(self):
        # Before navigation, wait safely for focus instead of cancelling the run.
        self.mouse.check()
        image = self.grab(self.hwnd)[0]
        # Work on this frozen frame while a separate, optional pointer glide runs.
        self.activity_glide(image)
        # Preserve long visible transcript lines in the initial observation;
        # the same OCR pass also supplies corroborated quotes for comments.
        with self.recognition_activity(image):
            lines = self.detector.ui_lines(image,max_aspect=120)
        from conversation_ocr import refine_timer_lines,reread_player_rows
        lines=refine_timer_lines(self.detector,image,lines)
        players=player_rows(lines,image)
        if not {'A','B'}<=players.keys():
            lines=reread_player_rows(self.detector,image,lines,players)
            players=player_rows(lines,image)
        from audio_lab.durable_io import write_json
        write_json(self.folder/'last_observation.json', {
            'at': datetime.now().astimezone().isoformat(),
            'lines': [{'text': text, 'score': float(score), 'box': np.asarray(q).tolist()}
                      for q, text, score in lines or []],
            'players': players,
        })
        if 'A' not in players:
            cv2.imwrite(str(self.folder/'missing_player_observation.png'),image)
        observed = question_marker(lines or [])
        # A visible Run with an unreadable Prompt is incomplete evidence,
        # not a changed question. Identity-critical clicks still require the
        # complete marker through their own preflight checks.
        expected_fields=dict(self.identity or ())
        observed_fields=dict(observed or ())
        comparable=('prompt' in observed_fields if 'prompt' in expected_fields
                    else bool(expected_fields and expected_fields.keys()<=observed_fields.keys()))
        if self.identity and comparable and not marker_matches(self.identity,observed):
            reader=getattr(getattr(self,'detector',None),'read_question_marker',None)
            verified=reader(image,fresh=True) if callable(reader) else ()
            if ((not isinstance(verified,(tuple,list)) or not marker_matches(self.identity,verified))
                    and not self.same_identity_pixels(image)):
                retry=getattr(self,'confirm_v2_identity_conflict',None)
                if not callable(retry) or not retry(observed,verified):
                    raise QuestionChanged('题号变化，停止旧题录音与评分。')
        players=player_rows(lines,image)
        from player_pixel_cache import remember
        from player_clock_templates import teach
        for player in players.values():
            remember(self,image,player)
            teach(self,image,player,lines)
        if players:
            identity=tuple(self.identity or ())
            if getattr(self,'player_layout_identity',None)!=identity:self.player_supplement_scans=0
            self.player_layout_identity=identity
        return image,lines or [],players

    def ensure_listening_started(self,initial=None,_gate_retry=0):
        image,lines,players=self.observe() if initial is None else initial
        observed=question_marker(lines)
        scoped=marker_matches(self.identity,observed) or self.same_identity_pixels(image)
        if not scoped:
            reader=getattr(getattr(self,'detector',None),'read_question_marker',None)
            marker=reader(image,fresh=True) if callable(reader) else ()
            scoped=isinstance(marker,(tuple,list)) and marker_matches(self.identity,marker)
        if not scoped:raise QuestionChanged('Start listening 本题绑定未通过，未点击。')
        a=players.get('A')
        if a is not None and (a['control']=='pause' or a['timer'][0]>0):
            self.status('A 已经起播或已有播放进度，按当前状态继续，不重复点击 Start listening。')
            return
        box=start_listening_button(lines,players,minimum_confidence=.6 if getattr(self,'v2_enabled',False) else .9)
        if box is None:return
        self.status('本题 Start listening 和 A 零点已确认，直接启动，随后核验起播。')
        class GateChangedBeforePress(RuntimeError):pass
        def unchanged_before_press():
            fresh=self.grab(self.hwnd)[0]
            if fresh.shape!=image.shape:raise GateChangedBeforePress()
            if getattr(self,'v2_enabled',False):
                from v2_gate_guard import validate
                if not validate(self,fresh,box,players['A']):raise GateChangedBeforePress()
                return
            x,y,w,h=box
            bx,by,bw,bh=players['A']['button']
            regions=((max(0,x-8),max(0,y-5),min(image.shape[1],x+w+8),min(image.shape[0],y+h+5)),
                     (max(0,bx-5),max(0,by-5),min(image.shape[1],bx+bw+230),min(image.shape[0],by+bh+8)))
            l,t,r,b=regions[0]
            # Hover/cursor paint must not look like a vanished dark gate.
            # A removed/moved gate changes most of this crop to page white.
            gate_changed=float(np.mean(np.abs(image[t:b,l:r].astype(np.int16)-fresh[t:b,l:r])))>12
            l,t,r,b=regions[1]
            player_changed=not np.array_equal(image[t:b,l:r],fresh[t:b,l:r])
            if not (np.array_equal(image,fresh) or self.same_identity_pixels(fresh)) or gate_changed or player_changed:
                raise GateChangedBeforePress()
        try:self.mouse.click_box(box,image.shape,before_press=unchanged_before_press,quick=True)
        except GateChangedBeforePress:
            # A genuine pixel/layout change is different from OCR text-box
            # jitter. Reobserve once; a vanished gate/running A needs no click.
            if _gate_retry>=1:raise RuntimeError('启动前页面仍在变化，未猜测点击。')
            return self.ensure_listening_started(self.observe(),_gate_retry=1)
        if isinstance(getattr(self,'folder',None),Path):
            from audio_lab.durable_io import write_json
            write_json(self.folder/'start_listening_click.json',{'at':datetime.now().astimezone().isoformat(),
                'identity':self.identity,'button':box,'actual_input_sent':not getattr(self,'offline_replay',False),
                'preclick_full_page_ocr':False,'state_change_reobservations':_gate_retry})
        expected_total=players['A']['timer'][1]
        x,y,w,h=players['A']['header']
        self.park_player_pointer(image,players['A'])
        anchor=players['A']
        if getattr(self,'fast_start_poll',False):
            # Removing the gate moves both cards. Rebind that known transition
            # once, rather than cropping the old header position twice.
            self.mouse.wait_observation(.5)
            self.charge_player_supplement('A','start_listening_layout_transition')
            frame,post_lines,post_players=self.observe()
            current=post_players.get('A')
            if current is None or current['timer'][1]!=expected_total:
                raise RuntimeError('首次播放后播放器布局未完整确认，未重复点击。')
            anchor=current
            scoped=marker_matches(self.identity,question_marker(post_lines)) or self.same_identity_pixels(frame)
            if not scoped:
                reader=getattr(self.detector,'read_question_marker',None)
                marker=reader(frame,fresh=True) if callable(reader) else ()
                scoped=isinstance(marker,(tuple,list)) and marker_matches(self.identity,marker)
            if not scoped:raise RuntimeError('首次播放后的题号未核验，未重复点击。')
            if marker_matches(self.identity,question_marker(post_lines)):
                self.bind_identity_pixels(frame,post_lines)
            if ((current['control']=='pause' and current['timer'][0]>0)
                    or (current['timer'][0]==expected_total and current.get('heard_full') is True)):
                self.status('Start listening 已响应；新播放器布局已一次绑定，继续完整录音。')
                return
        for _ in range(8):
            self.mouse.wait(.3)
            if getattr(self,'fast_start_poll',False):
                try:
                    frame,a=self.read_player(anchor)
                except PlayerRecognitionLimit:
                    raise
                except RuntimeError:
                    a=None
                identity_ok=a is not None and self.same_identity_pixels(frame)
                if a is not None and not identity_ok:
                    reader=getattr(self.detector,'read_question_marker',None)
                    marker=reader(frame,fresh=True) if callable(reader) else ()
                    if isinstance(marker,(tuple,list)) and marker_matches(self.identity,marker):
                        identity_ok=True
                        self.bind_identity_pixels(frame,getattr(self.detector,'last_marker_lines',()) or ())
                if a is not None and identity_ok:
                    if a['timer'][1]!=expected_total:
                        raise RuntimeError('Start listening 响应后时长变化，未重复点击。')
                    if a['control']=='pause' and a['timer'][0]>0:
                        self.status('Start listening 已响应，A 计时已推进；继续核对完整播放。')
                        return
                    if a['timer'][0]==expected_total and a.get('heard_full') is True:
                        self.status('Start listening 已响应，A 首听已完整结束；继续完整录音流程。')
                        return
                    continue
            frame,lines,players=self.observe()
            if 'A' in players:anchor=players['A']
            a=players.get('A')
            # The start gate can remain painted briefly after playback begins.
            # Its pre-click zero/idle validator must not reject that transition.
            gate_visible=any(score>=.9 and re.sub('[^a-z]','',text.lower())=='startlistening'
                             for _,text,score in lines)
            if a is not None and a['timer'][1]!=expected_total:
                raise RuntimeError('Start listening 响应后时长变化，未重复点击。')
            progressed=(a is not None and (a['control']=='pause' and a['timer'][0]>0 or
                         a['timer'][0]==expected_total and a.get('heard_full') is True))
            if not gate_visible and progressed:
                identity_ok=marker_matches(self.identity,question_marker(lines)) or self.same_identity_pixels(frame)
                if not identity_ok:
                    reader=getattr(getattr(self,'detector',None),'read_question_marker',None)
                    marker=reader(frame,fresh=True) if callable(reader) else ()
                    identity_ok=isinstance(marker,(tuple,list)) and marker_matches(self.identity,marker)
                if identity_ok:
                    self.status('Start listening 已响应，A 计时已推进；继续核对完整播放。')
                    return
        raise RuntimeError('Start listening 点击后未确认播放推进，未重复点击。')

    def scroll_page(self,image,down=True,notches=3):
        from conversation_pointer import page_scroll_point
        cache=getattr(self,'player_pixel_cache',{})
        players={name:entry['player'] for name,entry in cache.items()
                 if entry.get('shape')==image.shape and entry.get('identity')==tuple(getattr(self,'identity',()) or ())}
        geometry=getattr(self.mouse,'geometry',None);expected=getattr(self.mouse,'expected',None)
        position=None
        if isinstance(geometry,(tuple,list)) and len(geometry)==4 and isinstance(expected,(tuple,list)) and len(expected)==2:
            x,y,w,h=geometry
            if w>0 and h>0:position=((expected[0]-x)*image.shape[1]/w,(expected[1]-y)*image.shape[0]/h)
        point=page_scroll_point(image,players,rng=getattr(self.mouse,'rng',None),position=position)
        self.mouse.scroll(image.shape,down=down,notches=notches,quick=True,
                          point=point)

    def quick_dialogue_view(self):
        """One player-only read after owned navigation, without transcript repair."""
        self.mouse.check()
        image=self.grab(self.hwnd)[0]
        # Bound A/B controls share a narrow left column. Reading that column
        # avoids decoding short transcript fragments elsewhere on the page.
        entries=[entry['player'] for name,entry in getattr(self,'player_pixel_cache',{}).items()
                 if name in ('A','B') and entry.get('identity')==tuple(getattr(self,'identity',()))
                 and entry.get('shape')==image.shape]
        left=max(0,min(p['header'][0] for p in entries)-12) if entries else 0
        right=min(image.shape[1],max(p['button'][0]+p['button'][2]+230 for p in entries)) if entries else image.shape[1]
        lines=[(np.asarray(q)+[left,0],t,s) for q,t,s in
               self.detector.ui_lines(image[:,left:right],max_aspect=20)]
        players=player_rows(lines,image)
        from player_pixel_cache import remember
        for name,player in players.items():remember(self,image,player,state_verified=True)
        return image,lines,players

    def top(self):
        image,lines,players = self.observe()
        # A visible, validated gate is already the startup view, even when a
        # tall instruction panel pushes A below the old 65% height cutoff.
        if ({'prompt','run'}<=dict(question_marker(lines) or ()).keys()
                and players.get('A',{}).get('control')=='play a'
                and players['A']['timer'][0]==0):
            if start_listening_button(lines,players) is not None:return image,lines,players
        # A complete question header plus the first player already establishes
        # the top view; avoid another wheel operation and full-page OCR.
        if ({'prompt','run'}<=dict(question_marker(lines) or ()).keys() and 'A' in players
                and players['A']['header'][1]<image.shape[0]*.65):
            return image,lines,players
        if 'A' in players and players['A']['header'][1]<image.shape[0]*.65:
            reader=getattr(getattr(self,'detector',None),'read_question_marker',None)
            if callable(reader):
                marker=reader(image,fresh=True)
                refined=getattr(self.detector,'last_marker_lines',None)
                if (isinstance(marker,(tuple,list)) and {'prompt','run'}<=dict(marker).keys()
                        and isinstance(refined,(tuple,list)) and question_marker(refined)==marker):
                    header=[entry for entry in refined if question_marker([entry])]
                    return image,[entry for entry in lines if not question_marker([entry])]+header,players
        self.scroll_page(image,down=False,notches=24)
        self.mouse.wait(.6)
        return self.observe()

    def find(self, name):
        cache=getattr(self,'player_pixel_cache',{})
        saved=cache.get(name)
        if isinstance(saved,dict):
            from player_pixel_cache import lookup
            self.mouse.check()
            image=self.grab(self.hwnd)[0]
            identity_ok=self.same_identity_pixels(image) or np.array_equal(image,saved['frame'])
            if not identity_ok:
                # A codec-shifted gray badge is not a displaced player. Read
                # only fresh identifier digits before considering layout OCR.
                reader=getattr(self.detector,'read_question_marker',None)
                marker=reader(image,fresh=True) if callable(reader) else ()
                if isinstance(marker,(tuple,list)) and marker_matches(self.identity,marker):
                    identity_ok=True
                    self.bind_identity_pixels(image,getattr(self.detector,'last_marker_lines',()) or ())
                elif isinstance(marker,(tuple,list)) and {'prompt','run'}<=dict(marker).keys():
                    raise QuestionChanged('当前题号已变化，未复用旧播放器位置。')
            cached=lookup(self,image,saved['player'],require_state=False) if identity_ok else None
            if cached is not None:
                bx,by,bw,bh=cached['button']
                if by+bh<=image.shape[0]*.82:
                    self.player_find_cache_hits=getattr(self,'player_find_cache_hits',0)+1
                    return image,cached
            if identity_ok and saved['shape']==image.shape:
                # A changing timer is not a changed layout. Reuse the discovered
                # row and read only its state, rather than rediscovering the page.
                x,y,w,h=saved['player']['header']
                from player_visual_profiles import same_text_pixels
                if (saved['player']['button'][1]+saved['player']['button'][3]<=image.shape[0]*.82
                        and same_text_pixels(image[y:y+h,x:x+w],saved['frame'][y:y+h,x:x+w])):
                    return self.read_player(saved['player'])
                from player_layout_tracking import relocate
                moved=relocate(self,image,name)
                if moved is not None:return self.read_player(moved)
            if name.startswith('Reference'):
                # Normal navigation between dialogue cards and the native
                # reference panel changes screen coordinates, not task state.
                # Re-find fresh label/icon/timer pixels before charging a
                # failed-state recovery against the layout-rebind budget.
                if not identity_ok:
                    from conversation_reference import verify_reference_identity
                    verify_reference_identity(self)
                try:return self.find_visible_player(name,verify_identity=True)
                except PlayerNotVisible:pass
            rebound=self.charge_player_supplement(name,'known_player_layout_not_relocated',image=image)
            if rebound is not None:return self.read_player(rebound)
        return self.find_visible_player(name)

    def find_visible_player(self,name,initial=None,*,verify_identity=False):
        """Shared bounded page navigation for normal lookup and layout recovery."""
        reference=name.startswith('Reference')
        pending=initial
        for step in range(12):
            image,lines,players = pending if pending is not None else self.observe()
            pending=None
            if verify_identity:
                marker=question_marker(lines)
                if ({'prompt','run'}<=dict(marker or ()).keys()
                        and not marker_matches(self.identity,marker)
                        and not self.same_identity_pixels(image)):
                    reader=getattr(self.detector,'read_question_marker',None)
                    refined=reader(image,fresh=True) if callable(reader) else ()
                    if not (isinstance(refined,(tuple,list)) and marker_matches(self.identity,refined)):
                        retry=getattr(self,'confirm_v2_identity_conflict',None)
                        if not callable(retry) or not retry(marker,refined):
                            raise QuestionChanged('寻找播放器时题号核验不一致，停止复用旧题位置。')
            player=players.get(name)
            if reference and player is None and lines:
                from conversation_reference import reread_reference_rows
                player=reread_reference_rows(self.detector,image,lines).get(name)
            if player is not None:
                # OCR can read Resume through the translucent sticky footer.
                # Keep the whole control well above browser/footer overlays.
                bx,by,bw,bh=player['button']
                if by+bh>image.shape[0]*.82:
                    self.scroll_page(image,down=True,notches=2)
                    self.mouse.wait(.35)
                    continue
                from player_pixel_cache import remember
                remember(self,image,player)
                return image,player
            if step == 0 and not (name=='B' and 'A' in players):
                if reference:
                    # A can be visible while the references above it are
                    # scrolled out; top()'s A shortcut is insufficient here.
                    self.scroll_page(image,down=False,notches=24)
                    self.mouse.wait(.6)
                else:pending=self.top()
            elif name=='A':
                # A is the first card. Scrolling down after a failed top read
                # moves it out of view and cannot repair its OCR.
                if step>=2:break
                self.mouse.wait(.2)
            else:
                self.scroll_page(image,down=True,notches=3)
        raise PlayerNotVisible('无法完整识别 Conversation '+name+' 的播放按钮和计时。')

    def charge_player_supplement(self,name,reason,*,image=None):
        if getattr(self,'player_layout_identity',None)!=tuple(getattr(self,'identity',()) or ()):return
        used=getattr(self,'player_supplement_scans',0)
        if image is not None:
            label='limit' if used>=2 else str(used+1)
            cv2.imwrite(str(self.folder/('player_supplement_'+label+'_'+name+'.png')),image)
        if used>=2 and getattr(self,'auto_rebind_players',False):
            return self.recover_player_layout(name)
        if used>=2:
            raise PlayerRecognitionLimit('本题集中识别后已补扫两次，仍有未知播放器状态；保留录音，不再重复扫描。')
        self.player_supplement_scans=used+1
        with (self.folder/'player_supplement_scans.jsonl').open('a',encoding='utf-8') as log:
            log.write(json.dumps({'player':name,'round':used+1,'reason':reason},ensure_ascii=False)+'\n')

    def recover_player_layout(self,name):
        """Rebind a verified current question, preserving live capture and results."""
        recovered=getattr(self,'rebound_player_names',set())
        checkpoint=getattr(self,'layout_recovery_checkpoints',{}).get(name)
        history=getattr(self,'player_read_history',{}).get(name,{})
        revision=getattr(self,'player_action_revisions',{}).get(name,0)
        advanced=checkpoint is not None and (
            revision!=checkpoint['revision'] or
            (history.get('total')==checkpoint['total'] and history.get('current',-1)>checkpoint['current']))
        if name in recovered and not advanced:
            raise PlayerRecognitionLimit('播放器重新绑定后仍无法核验状态；已保留录音和现场，未猜测点击。')
        saved=getattr(self,'player_pixel_cache',{}).get(name)
        expected_total=saved['player']['timer'][1] if saved else None
        # Native audio metadata is initially 0:00/0:00 until the first load.
        # Zero is unknown, not a previously verified duration.
        if expected_total is not None and expected_total<=0:expected_total=None
        began=time.monotonic()
        self.status('播放器局部识别未通过，正在自动核对题号并重新绑定布局；保留录音继续处理。')
        image,lines,players=self.observe()
        marker=question_marker(lines)
        scoped=marker_matches(self.identity,marker) or self.same_identity_pixels(image)
        if not scoped:
            reader=getattr(self.detector,'read_question_marker',None)
            previous_marker=marker
            marker=reader(image,fresh=True) if callable(reader) else ()
            if (not isinstance(marker,(tuple,list)) or not {'prompt','run'}<=dict(marker).keys()) and {'prompt','run'}<=dict(previous_marker).keys():
                marker=previous_marker
            scoped=isinstance(marker,(tuple,list)) and marker_matches(self.identity,marker)
        header_restored=False
        if not scoped:
            if isinstance(marker,(tuple,list)) and {'prompt','run'}<=dict(marker).keys():
                raise QuestionChanged('播放器重新绑定时读到另一题，停止复用旧题位置。')
            # A player can be clear while scrolling has put the question badge
            # outside the viewport. Restore the actual header once, then use
            # the players observed in THAT new frame, never stale coordinates.
            image,lines,players=self.top()
            header_restored=True
            marker=question_marker(lines)
            scoped=marker_matches(self.identity,marker) or self.same_identity_pixels(image)
            if not scoped:
                reader=getattr(self.detector,'read_question_marker',None)
                previous_marker=marker
                marker=reader(image,fresh=True) if callable(reader) else ()
                if (not isinstance(marker,(tuple,list)) or not {'prompt','run'}<=dict(marker).keys()) and {'prompt','run'}<=dict(previous_marker).keys():
                    marker=previous_marker
                scoped=isinstance(marker,(tuple,list)) and marker_matches(self.identity,marker)
            if not scoped and isinstance(marker,(tuple,list)) and {'prompt','run'}<=dict(marker).keys():
                raise QuestionChanged('返回题号区后读到另一题，停止复用旧题位置。')
        # Reuse the original navigation loop below the cache/supplement branch.
        # Calling find() here would re-enter recovery with the exhausted budget.
        navigation_used=False
        candidate=players.get(name)
        if scoped and (candidate is None or candidate['button'][1]+candidate['button'][3]>image.shape[0]*.82):
            self.bind_identity_pixels(image,lines)
            navigation_used=True
            try:
                image,candidate=self.find_visible_player(name,(image,lines,players),verify_identity=True)
                players={name:candidate}
                # The helper may have scrolled; old OCR belongs to the old frame.
                lines=[]
            except QuestionChanged:raise
            except PlayerNotVisible:
                players={}
        problem=('question_identity_unreadable' if not scoped else 'player_missing' if (name not in players or
                 players[name]['button'][1]+players[name]['button'][3]>image.shape[0]*.82) else
                 'duration_changed' if expected_total is not None and players[name]['timer'][1]!=expected_total else None)
        if problem:
            from audio_lab.durable_io import write_json
            write_json(self.folder/'player_layout_recovery_failure.json',{
                'reason':problem,'player':name,'expected_identity':self.identity,
                'observed_identity':list(marker) if isinstance(marker,(tuple,list)) else [],
                'expected_total':expected_total,'observed_player':players.get(name)})
            detail={'question_identity_unreadable':'返回题号区后仍未读全本题 Prompt/Run',
                    'player_missing':'已确认同题，但未读清 '+name+' 播放器',
                    'duration_changed':name+' 总时长与原记录不一致'}[problem]
            raise PlayerRecognitionLimit('播放器重新绑定失败：'+detail+'；已保存识别现场，未猜测点击。')
        recovered.add(name);self.rebound_player_names=recovered
        checkpoints=getattr(self,'layout_recovery_checkpoints',{})
        checkpoints[name]={'current':players[name]['timer'][0],'total':players[name]['timer'][1],'revision':revision}
        self.layout_recovery_checkpoints=checkpoints
        self.player_supplement_scans=0
        from player_pixel_cache import remember
        remember(self,image,players[name])
        if marker_matches(self.identity,question_marker(lines)):
            self.bind_identity_pixels(image,lines)
        with (self.folder/'player_layout_recovery.jsonl').open('a',encoding='utf-8') as log:
            log.write(json.dumps({'player':name,'identity':self.identity,'seconds':time.monotonic()-began,
                'basis':'fresh_same_question_and_player_read','header_restored':header_restored,'shared_navigation_used':navigation_used,'capture_preserved':self.capture is not None,
                'observed_player':players[name]},ensure_ascii=False)+'\n')
        self.status('本题播放器已自动重新绑定，继续当前流程。')
        return players[name]

    def read_player(self, anchor,_retry=0,_pixel_retry=0):
        # Native-pixel crop keeps timer polling fast without guessing coordinates.
        image = self.grab(self.hwnd)[0]
        recent=getattr(self,'player_pixel_cache',{}).get(anchor['name'])
        if recent is not None and recent['identity']==tuple(getattr(self,'identity',()) or ()) and recent['shape']==image.shape:
            candidate=recent['player'];rx,ry,rw,rh=candidate['header']
            from player_visual_profiles import same_text_pixels
            if same_text_pixels(image[ry:ry+rh,rx:rx+rw],recent['frame'][ry:ry+rh,rx:rx+rw]):
                # Callers can hold an old anchor while a verified scroll
                # rebind has already updated this same question's layout.
                anchor=candidate
            elif self.same_identity_pixels(image):
                # Removing Start listening moves both cards upward. Polling
                # must follow that same verified heading, just as find() does.
                from player_layout_tracking import relocate
                moved=relocate(self,image,anchor['name'])
                if moved is not None:anchor=moved
        from player_pixel_cache import lookup,remember
        cached=lookup(self,image,anchor)
        if cached is not None:
            self.mouse.check_context(require_focus=False)
            self.player_pixel_cache_hits=getattr(self,'player_pixel_cache_hits',0)+1
            self.publish_player_observation(cached,cache_hit=True)
            return image,cached
        from player_clock_templates import read as read_clock,teach as teach_clock
        from player_timeline_state import read as read_timeline
        visual=read_timeline(self,image,anchor)
        glyph_hit=False
        if visual is None:
            visual=read_clock(self,image,anchor)
            glyph_hit=visual is not None
        if visual is not None:
            self.mouse.check_context(require_focus=False)
            if glyph_hit:self.player_clock_template_hits=getattr(self,'player_clock_template_hits',0)+1
            remember(self,image,visual,state_verified=True)
            self.publish_player_observation(visual,template_hit=glyph_hit)
            return image,visual
        if _pixel_retry<2:
            # A remote frame can catch the Play/Pause opacity transition.
            # Wait for two fresh pixel-only observations before spending a
            # supplementary OCR round on a half-painted button.
            self.mouse.wait_observation(.12)
            return self.read_player(anchor,_retry=_retry,_pixel_retry=_pixel_retry+1)
        # Native reference controls have no Conversation Play/Pause word
        # template. Read their small native icon/timer crop directly; rebinding
        # the whole page here can outlast a four-second reference recording.
        # A hover/pressed button need not match a learned pixel template.
        # Read this small current crop before charging a whole-layout scan.
        supplement_charged=False
        x,y,w,h = anchor['header']; bx,by,bw,bh = anchor['button']
        top=max(0,y-6); bottom=min(image.shape[0],by+bh+16)
        right=min(image.shape[1],max(x+w+15,bx+bw+230))
        crop=image[top:bottom,max(0,x-10):right]
        # Small timer glyphs need enlargement; map fresh boxes back to native pixels.
        from player_control_crop import read as read_control_crop
        mapped=read_control_crop(self.detector,image,anchor) if anchor['name'] in ('A','B') else None
        if mapped is None:
            lines = self.detector.ui_lines(cv2.resize(crop,None,fx=2,fy=2,
                                                    interpolation=cv2.INTER_CUBIC))
            offset=np.array([max(0,x-10),top])
            mapped=[(np.asarray(q)/2+offset,text,score) for q,text,score in lines or []]
        player=player_rows(mapped,image).get(anchor['name'])
        if player is None and anchor['name'].startswith('Reference'):
            from conversation_reference import reference_rows
            player=reference_rows(mapped,image).get(anchor['name'])
        if player is None:
            # Cropping can remove context needed by the text detector. Recheck
            # the same current image, never authorize a click from cached boxes.
            # Finish fresh full-frame/button/timer repairs below before charging
            # layout recovery. Charging here can raise its cap while the same
            # frame still contains a perfectly readable current control.
            mapped=self.detector.ui_lines(image,max_aspect=24)
            from conversation_ocr import refine_timer_lines
            mapped=refine_timer_lines(self.detector,image,mapped)
            player=player_rows(mapped,image).get(anchor['name'])
            if player is None and anchor['name'].startswith('Reference'):
                from conversation_reference import reread_reference_rows
                player=reread_reference_rows(self.detector,image,mapped).get(anchor['name'])
        if player is None and anchor['name'] in ('A','B'):
            # At completion Resume/Pause becomes a small dark Play button.
            # Whole-frame OCR sometimes drops its white text. Reread only
            # the current button pixels, bounded before a fresh timer box.
            timers=[np.asarray(q) for q,text,score in mapped or []
                    if score>=.8 and parse_timer(text) is not None
                    and abs(np.asarray(q)[:,1].min()-by)<20
                    and np.asarray(q)[:,0].min()>bx]
            if len(timers)==1:
                lx=max(0,bx-12);ly=max(0,by-10)
                rx=min(image.shape[1],int(timers[0][:,0].min())-2)
                ry=min(image.shape[0],by+bh+10)
                if rx>lx and ry>ly:
                    label_lines=self.detector.ui_lines(cv2.resize(image[ly:ry,lx:rx],None,
                        fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
                    mapped=list(mapped)+[(np.asarray(q)/3+[lx,ly],text,score)
                        for q,text,score in label_lines or []]
                    player=player_rows(mapped,image).get(anchor['name'])
        if player is None:
            from conversation_ocr import separator_timer
            name=anchor['name'];now=time.monotonic()
            history=getattr(self,'player_read_history',{}).get(name)
            votes=getattr(self,'separator_timer_votes',{})
            previous=votes.get(name)
            for quad,text,score in mapped or []:
                timer=separator_timer(text,anchor.get('timer',(0,0))[1]) if score>=.9 else None
                if timer is None or history is None:continue
                elapsed,total=timer
                if (total!=history['total'] or elapsed<history['current'] or
                        elapsed-history['current']>now-history['monotonic']+2.25):continue
                votes[name]={'current':elapsed,'total':total,'monotonic':now}
                self.separator_timer_votes=votes
                if (previous is None or previous['total']!=total or elapsed<previous['current']
                        or elapsed-previous['current']>now-previous['monotonic']+2.25):continue
                canonical=f'{elapsed//60}:{elapsed%60:02d} / {total//60}:{total%60:02d}'
                repaired=[(q,canonical if q is quad else t,s) for q,t,s in mapped]
                player=player_rows(repaired,image).get(name)
                if player is not None:
                    with (self.folder/'timer_separator_recovery.jsonl').open('a',encoding='utf-8') as log:
                        log.write(json.dumps({'player':name,'raw':text,'decoded':timer,
                            'basis':'literal_digits_two_fresh_time_consistent_observations'})+'\n')
                    break
        # Play/Pause have different text bounds; compare the stable row origin
        # and header position, not glyph width/height across a state change.
        stable = player is not None
        if stable:
            old,new=anchor['button'],player['button']
            stable=(abs(old[0]+old[2]/2-new[0]-new[2]/2)<=12
                    and abs(old[1]+old[3]/2-new[1]-new[3]/2)<=12
                    and max(abs(anchor['header'][i]+anchor['header'][i+2]/2
                                -player['header'][i]-player['header'][i+2]/2) for i in (0,1))<=5
                    and .35<=new[2]/max(1,old[2])<=2.8
                    and .35<=new[3]/max(1,old[3])<=2.8)
        if not stable:
            if player is not None and getattr(self,'identity',None) and self.same_identity_pixels(image):
                old_header=anchor['header'];new_header=player['header'];old_button=anchor['button'];new_button=player['button']
                header_delta=[new_header[i]+new_header[i+2]/2-old_header[i]-old_header[i+2]/2 for i in (0,1)]
                button_delta=[new_button[i]+new_button[i+2]/2-old_button[i]-old_button[i+2]/2 for i in (0,1)]
                if (player['timer'][1]==anchor.get('timer',player['timer'])[1]
                        and max(abs(a-b) for a,b in zip(header_delta,button_delta))<=4):
                    # The charged supplementary scan found both controls at
                    # the same translation and freshly verified this task.
                    anchor=dict(player);stable=True
                    self.player_layout_rebinds=getattr(self,'player_layout_rebinds',0)+1
        if not stable:
            if player is None and _retry<2:
                # A forwarded hand cursor can hide Resume after seeking. Give
                # fresh local reads a chance before the layout cap can raise.
                # Moving away does not press Play or authorize a recording.
                if _retry==0:self.park_player_pointer(image,anchor)
                self.mouse.wait_observation(.15)
                return self.read_player(anchor,_retry=_retry+1)
            if not supplement_charged and not anchor['name'].startswith('Reference'):
                rebound=self.charge_player_supplement(anchor['name'],'local_player_layout_not_verified',image=image)
                if rebound is not None:return self.read_player(rebound)
            from audio_lab.durable_io import write_json
            write_json(self.folder/'player_read_failure.json',{
                'player':anchor['name'], 'anchor':anchor, 'observed':player,
                'lines':[{'text':text,'score':float(score),'box':np.asarray(q).tolist()}
                         for q,text,score in mapped or []]})
            if anchor['name'].startswith('Reference'):
                cv2.imwrite(str(self.folder/'native_reference_read_failure.png'),image)
                raise NativeReferenceReadUnavailable('播放器定位变化或计时不可读，停止录音。')
            raise RuntimeError('播放器定位变化或计时不可读，停止录音。')
        # Reading a visible frame sends no input; click/scroll still require focus.
        self.mouse.check_context(require_focus=False)
        # OCR glyph bounds can fluctuate by 1–2px on the same stationary
        # heading. Stability was checked above; retain the discovered layout.
        player['header']=anchor['header']
        from player_pixel_cache import region
        player['_pixel_box']=region(image,anchor)
        teach_clock(self,image,player,mapped)
        remember(self,image,player,state_verified=True)
        self.publish_player_observation(player)
        return image,player

    def publish_player_observation(self,player,cache_hit=False,template_hit=False):
        history=getattr(self,'player_read_history',{})
        history[player['name']]={'current':player['timer'][0],'total':player['timer'][1],
                                 'monotonic':time.monotonic(),'control':player['control']}
        self.player_read_history=history
        # Persist each verified observation before a later error can discard
        # the in-memory readings. This journal is evidence, not splice approval.
        with (self.folder/'playback_journal.jsonl').open('a',encoding='utf-8') as journal:
            journal.write(json.dumps({'at':datetime.now().astimezone().isoformat(),
                'monotonic':time.monotonic(),'identity':getattr(self,'identity',()),
                'player':player['name'],'control':player['control'],
                'unchanged_pixels_cache_hit':cache_hit,
                'verified_glyph_template_hit':template_hit,
                'timer_source':player.get('timer_source','literal_timer_ocr_or_exact_pixels'),
                'measured_progress_seconds':player.get('measured_progress_seconds'),
                'current':player['timer'][0],'total':player['timer'][1],
                'capture_folder':str(getattr(self,'current_capture_folder',None) or '')},
                ensure_ascii=False)+'\n')

    def wait_end(self, player, recording=False, origin_confirmed=False,origin_reading=None):
        total=player['timer'][1]
        deadline=time.monotonic()+total+25
        previous=-1; previous_at=None; changed=time.monotonic(); readings=[]
        while time.monotonic()<deadline:
            image,current=self.read_player(player)
            now=time.monotonic(); elapsed,duration=current['timer']
            # Recheck a single implausible OCR read before discarding an
            # otherwise continuous capture. Keep it only in the raw journal.
            baseline=origin_reading if origin_confirmed and origin_reading is not None else (
                readings[0] if readings else None)
            if (recording and baseline is not None and duration==total and elapsed>=previous
                    and elapsed-baseline['current']>now-baseline['monotonic']+2.25):
                image,current=self.read_player(player)
                now=time.monotonic(); elapsed,duration=current['timer']
            if image is not None and now-getattr(self,'last_playback_progress',0)>=3:
                self.last_playback_progress=now
                self.send('conversation_progress',{'phase':'录音' if recording else '等待播放结束',
                    'player':player['name'],'current':elapsed,'total':total})
            readings.append({'monotonic':now,'current':elapsed,'total':duration,'control':current['control']})
            if duration!=total or elapsed<previous:
                raise RuntimeError('播放计时重置或时长变化，不能使用不完整录音。')
            # Remote frames can lag, then catch up in one refresh. Compare
            # against the whole observed interval, not the last stale frame.
            baseline=baseline if baseline is not None else readings[0]
            # Warm-up playback is discarded before a clean full recording.
            # Native metadata/remote frames may catch up there; it is not
            # recording continuity evidence and must not abort capture setup.
            if recording and elapsed-baseline['current']>now-baseline['monotonic']+2.25:
                raise RuntimeError('播放计时异常跳跃，保留录音等待核对。')
            if recording and current['control']!='pause' and elapsed<total:
                raise RuntimeError('录制中途播放已暂停，保留已有录音及缺口证据。')
            if recording and not origin_confirmed and len(readings)==1 and elapsed>3:
                raise RuntimeError('没有观察到从头播放，保留失败录音。')
            if elapsed!=previous: changed=now
            if elapsed==total:
                return readings
            if now-changed>15:
                raise RuntimeError('播放超过 15 秒无进展。')
            previous=elapsed
            previous_at=now
            self.mouse.wait_observation(.35)
        raise RuntimeError('完整播放未在期限内完成。')

    def stop_capture(self):
        if self.capture is None:
            return
        (self.current_capture_folder/'STOP').touch()
        try:
            self.capture.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.capture.terminate(); self.capture.wait(timeout=5)
            raise RuntimeError('录音未正常保存。')
        finally:
            self.capture=None

    def click_player(self,image,player,before_press=None):
        if player['name'].startswith('Reference'):
            # Native controls are only a few pixels wide. The forwarded cursor
            # can cover the entire icon once moved onto it.
            if before_press is not None:
                before_press()
            self.mouse.click_box(player['button'],image.shape,quick=True)
            if (player['name']=='Reference1' and player['control'].startswith('play ')
                    and isinstance(getattr(self,'phase_started',None),(int,float))
                    and isinstance(getattr(self,'folder',None),Path)
                    and not (self.folder/'first_reference_click.json').exists()):
                from audio_lab.durable_io import write_json
                write_json(self.folder/'first_reference_click.json',{
                    'at':datetime.now().astimezone().isoformat(),
                    'seconds_from_identify':round(time.monotonic()-self.phase_started,3),
                    'identity':self.identity,'player':'Reference1','actual_input_sent':True})
            self.note_player_action(player['name'])
            getattr(self,'completed_player_epochs',{}).pop(player['name'],None)
            self.park_player_pointer(image,player)
            return
        from conversation_ocr import button_bounds
        bx,by,bw,bh=player['button']
        quad=np.array([[bx,by],[bx+bw,by],[bx+bw,by+bh],[bx,by+bh]])
        boundary=button_bounds(image,quad)
        # Never target a one-pixel text edge: remote scaling can round it out
        # of the button. Use verified interior padding, or the inset label.
        press=(bx+2,by+2,max(1,bw-4),max(1,bh-4))
        if boundary is not None:
            x,y,w,h=boundary
            margin=max(3,min(6,h//6))
            bottom=by+bh+1;inside_bottom=y+h-margin
            if inside_bottom-bottom>=3:
                press=(x+margin,bottom,max(1,w-2*margin),inside_bottom-bottom)
            else:
                press=(x+margin,y+margin,max(1,w-2*margin),max(1,h-2*margin))
        def verified_press():
            point=getattr(self.mouse,'expected',None)
            before_press()
            current=getattr(self.mouse,'expected',None)
            if isinstance(point,(tuple,list)) and isinstance(current,(tuple,list)) and tuple(point)!=tuple(current):
                # read_player may clear a forwarded hand cursor to read Pause.
                # Do not send mouse-down at that cleared, non-button position.
                # Reposition only after fresh pixels prove this SAME control
                # and header stayed at the bound location; no extra page OCR.
                fresh=self.grab(self.hwnd)[0]
                from player_visual_profiles import same_text_pixels
                def unchanged(box):
                    x,y,w,h=box
                    return same_text_pixels(image[y:y+h,x:x+w],fresh[y:y+h,x:x+w])
                verified=fresh.shape==image.shape and unchanged(player['header']) and unchanged(player['button'])
                if not verified and fresh.shape==image.shape and getattr(self,'v2_enabled',False):
                    from v2_gate_guard import same_control
                    verified=same_control(self,fresh,player)
                if not verified:
                    raise ReplayInterference('点击前播放器像素或布局变化，未按旧坐标点击。')
                self.mouse.move((press[0]+press[2]/2,press[1]+press[3]/2),image.shape,quick=True)
        if before_press is None:self.mouse.click_box(press,image.shape,quick=True)
        else:self.mouse.click_box(press,image.shape,before_press=verified_press,quick=True)
        self.note_player_action(player['name'])
        getattr(self,'completed_player_epochs',{}).pop(player['name'],None)

        self.park_player_pointer(image,player)

    def note_player_action(self,name):
        revisions=getattr(self,'player_action_revisions',{})
        revisions[name]=revisions.get(name,0)+1
        self.player_action_revisions=revisions

    def park_player_pointer(self,image,player):
        # The forwarded remote cursor can hide the newly rendered Pause text.
        # Move away before the next independently recognized playback frame.
        from conversation_pointer import nearby_clear_point
        point=nearby_clear_point(image,player,rng=getattr(self.mouse,'rng',None))
        if point is not None:self.mouse.move(point,image.shape,quick=True)

    def save_capture_recovery_plan(self):
        folder=self.current_capture_folder
        if folder is None:return
        name=folder.name.removeprefix('capture_')
        total=self.durations.get(name)
        if total is None:return
        from conversation_capture_evidence import recovery_plan
        from audio_lab.durable_io import write_json
        rows=[]
        journal=self.folder/'playback_journal.jsonl'
        if journal.exists():
            for line in journal.read_text(encoding='utf-8').splitlines():
                try:rows.append(json.loads(line))
                except ValueError:rows.append({})
        plan=recovery_plan(rows,identity=self.identity,player=name,total=total,
                           capture_folder=str(folder))
        plan['audio_preserved']=(folder/'whole.wav').is_file()
        write_json(folder/'recovery_plan.json',plan)

    def try_partial_record(self,name,total):
        backend=getattr(self,'recovery_backend',None)
        if backend is None:return False
        if callable(backend) and not hasattr(backend,'seed_segments'):
            backend=backend(self);self.recovery_backend=backend
        kind=getattr(backend,'mapping_kind',None)
        if kind!='player_clock_verified' and not (getattr(self,'offline_replay',False) and kind=='archive_file_clock'):
            raise RuntimeError('补录接口没有经过核验的播放器时间映射，未开始补录。')
        seeds=backend.seed_segments(self.identity,name,total)
        if seeds is None:return False
        if not seeds:raise RuntimeError('没有可复用的已核验片段，未自动整段重录。')
        from conversation_partial_capture import repair
        output=self.folder/(name+'.wav')
        def capture(start,end):
            return backend.capture_verified(self.identity,name,total,start,end)
        validator=getattr(backend,'preflight_capture',None)
        def preflight(start,end):
            if callable(validator):return validator(self.identity,name,total,start,end)
        heard=backend.heard_until(self.identity,name,total)
        self.status('复用 '+name+' 已有录音，仅补缺失片段。')
        import math
        manifest=repair(seeds,capture,identity=self.identity,player=name,total=total,output=output,
                        heard_until=heard,preflight=preflight,max_capture_seconds=15,
                        max_attempts=min(24,math.ceil(total/15)+3))
        result=json.loads(manifest.read_text(encoding='utf-8'))
        if result['state']!='complete':
            raise RuntimeError('局部补录未通过完整性核验，原录音保留：'+result['state'])
        from audio_lab.durable_io import write_json
        write_json(self.folder/(name+'_playback.json'),{
            'expected_seconds':total,'recorded_seconds':total,'source':'verified_partial_capture',
            'complete_playback_observed':kind=='player_clock_verified',
            'complete_recording_file_verified':True,'mapping_kind':kind,
            'repair_manifest':str(manifest),'offline_replay':bool(getattr(self,'offline_replay',False))})
        self.status(name+' 局部补录与拼接核验完成。')
        return True

    def start_capture(self,name,revision=0):
        self.current_capture_folder=self.folder/('capture_'+name+('_retry_'+str(revision) if revision else ''))
        self.current_capture_folder.mkdir()
        capture_log=(self.current_capture_folder/'capture.log').open('w',encoding='utf-8')
        self.capture=subprocess.Popen([str(ROOT/'audio_lab/.venv/Scripts/python.exe'),str(ROOT/'audio_lab/live_capture.py'),
                                       '--folder',str(self.current_capture_folder)],stdout=capture_log,stderr=subprocess.STDOUT,
                                      creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        capture_log.close()
        for _ in range(60):
            if self.capture.poll() is not None:
                raise RuntimeError('录音设备未成功启动；查看 capture.log。')
            try:
                if json.loads((self.current_capture_folder/'capture_status.json').read_text(encoding='utf-8'))['state']=='recording':return
            except (OSError,ValueError,KeyError):pass
            self.mouse.wait(.1)
        raise RuntimeError('等待录音就绪超时。')

    def pause_for_recording(self,player,*,check_replay_context=True,finish_near_end=False):
        from conversation_replay import ReplayDriver,PlaybackPauseUnresponsive
        driver=ReplayDriver(self,[],check_replay_context=check_replay_context)
        try:
            paused=driver.pause(player,finish_near_end=finish_near_end)
            return driver.last_pause_image,paused
        except PlaybackPauseUnresponsive:
            # Pause was actually attempted and observed twice. Do not keep
            # toggling it or abandon the round: let this old playback end.
            self.status(player['name']+' 暂停未响应：自动等待旧播放结束，再继续完整录音，无需手动恢复。')
            self.wait_end(player)
            image,ended=self.read_player(player)
            if ended['timer']!=(player['timer'][1],player['timer'][1]) or ended['control']=='pause':
                raise RuntimeError('旧播放结束尚未核验，未继续录制。')
            return image,ended

    def pause_other_player(self,name):
        from conversation_fast_start import completed_a_unchanged,prepare_successor
        if name=='B' and completed_a_unchanged(self):
            # A was just validated and saved; no intervening input/replay.
            # Finding it again after scrolling to B caused the Nov27 recovery.
            return
        scope=getattr(self,'reference_capture_scope',None)
        if (name.startswith('Reference') and isinstance(scope,tuple) and len(scope)==2
                and scope[0]==tuple(getattr(self,'identity',()) or ())
                and type(scope[1]) is int and scope[1]==getattr(self.mouse,'interference_count',None)):
            # Both dialogues were already observed idle for this same task.
            # References do not auto-start them; visiting A again here moves
            # the panel and can invalidate the next native-control anchor.
            return
        other='B' if name=='A' else 'A'
        _,player=self.find(other)
        _,paused=ConversationAuto.pause_for_recording(self,player)
        if name=='A':prepare_successor(self,paused)

    def record(self,name):
        # Quieten the sibling BEFORE locating/resetting this player. Visiting
        # the other card after zeroing can scroll/rebind and let A→B autoplay
        # invalidate the freshly verified recording origin.
        self.pause_other_player(name)
        from conversation_fast_start import locate_successor
        successor=locate_successor(self) if name=='B' else None
        image,player=successor if successor is not None else self.find(name)
        if successor is not None:
            # Locating B and starting the audio device both take time while
            # the page can autoplay it. Inspect the bound row before opening
            # a recorder, so a missed beginning is reset outside the capture.
            image,player=self.read_player(player)
        self.last_player=player
        elapsed,total=player['timer']
        self.durations[name]=total
        if total>290:
            raise RuntimeError('当前音频超过本地模型已支持的完整时长，停止而不截断。')
        if self.try_partial_record(name,total):return
        if 0<elapsed<total or (elapsed==0 and player['control']=='pause'):
            self.status('暂停 '+name+' 当前旧播放并核对归零，准备完整录制。')
            image,player=self.reset_for_recording(image,player)
        elif 'pause' in player['control']:
            self.wait_end(player)
            image,player=self.find(name)
        # Keep the freshly verified zero anchor; no sibling navigation here.
        self.start_capture(name)
        self.status('自动完整录制 Conversation '+name+'，时长 '+str(total)+' 秒。')
        # The card was just located after pausing its sibling. Recorder startup
        # needs a fresh control/timer check, not another full-page OCR scan.
        try:image,player=self.read_player(player)
        except RuntimeError:image,player=self.find(name)
        if player['timer'][0] not in (0,total) or 'pause' in player['control']:
            self.status('录音设备准备时网页已自动起播；保留旧片段，暂停归零后重开干净录音。')
            self.stop_capture()
            image,player=self.reset_for_recording(image,player)
            self.start_capture(name,revision=1)
            # reset_for_recording already verified this same row twice at
            # zero. find() restores an offscreen badge and navigates again;
            # the Nov27 retry recorded 32 seconds of that idle navigation.
            image,player=self.read_player(player)
            if name not in ('A','B') and (player['timer'][0] not in (0,total) or 'pause' in player['control']):
                raise RuntimeError('重开录音后起播状态再次变化，保留证据并停止。')
            # Dialogue races here are handled by the same bounded origin
            # recovery below, including paused nonzero playback positions.
        self.last_player=player
        observed=self.start_with_origin_recovery(image,player,total)
        player=observed
        readings=[{'monotonic':time.monotonic(),'current':observed['timer'][0],
                   'total':total,'control':observed['control']}]
        origin=getattr(self,'recording_press_origin',None)
        if not isinstance(origin,dict) or origin.get('player')!=name or origin.get('total')!=total:
            origin=readings[0]
        elif observed['timer'][0]>3:
            readings.insert(0,{**origin,'evidence_kind':'verified_press_origin'})
        readings.extend(self.wait_end(player,recording=True,origin_confirmed=True,origin_reading=origin))
        self.finish_capture(name,total,readings)

    def start_with_origin_recovery(self,image,player,total):
        name=player['name']
        for attempt in range(3):
            revision=f'origin_{attempt}' if attempt else ''
            try:
                if revision:
                    return self.start_recording_player(image,player,total,retry_prefix=revision)
                return self.start_recording_player(image,player,total)
            except (PlaybackOriginMissed,NativeReferenceReadUnavailable) as exc:
                if attempt==2:raise
                if name in ('A','B') and isinstance(exc,PlaybackOriginMissed):
                    # A→B autoplay can race the idle check while the pointer
                    # approaches Play. Reject that partial recording, then
                    # recover THIS player within the same question/worker.
                    self.stop_capture()
                    self.status(name+' 自动接播错过零点：已保存失败片段，自动暂停归零并重录本段；保留另一段完整录音。')
                    image,player=self.find(name)
                    if player['timer'][1]!=total:
                        raise RuntimeError('对话重录前时长变化，未继续录制。')
                    image,player=self.reset_for_recording(image,player)
                    if player['timer'][1]!=total or player['timer'][0] not in (0,total) or player['control']=='pause':
                        raise RuntimeError('对话重录前起点未核验，未继续录制。')
                    self.start_capture(name,revision=f'origin_{attempt+1}')
                    self.last_player=player
                    continue
                if not name.startswith('Reference'):raise
                self.stop_capture()
                self.status(name+' 起播证据未核验完整：保留旧片段，重新识别并等待本次播放结束后完整录制。')
                image,player=self.find(name)
                if player['timer'][1]!=total:raise RuntimeError('参考音重录前时长变化。')
                if player['control']=='pause':self.wait_end(player)
                from conversation_reference import verify_reference_identity
                verify_reference_identity(self)
                image,player=self.find(name)
                if player['timer']!=(total,total) or player['control']!='play '+name.lower():
                    raise RuntimeError('参考音旧播放尚未确认结束，未重新录制。')
                self.start_capture(name,revision=f'origin_{attempt+1}')
                self.last_player=player

    def start_recording_player(self,image,player,total,*,retry_prefix=''):
        """Retry only a freshly verified idle origin; never toggle live audio."""
        class AlreadyPlaying(Exception):pass
        self.recording_press_origin=None
        for attempt in range(3):
            image,current=self.read_player(player)
            if current['timer'][1]!=total:
                raise RuntimeError('起播时总时长变化，保留录音并停止。')
            if current['control']=='pause':
                if confirmed_playback_start(current,total):return current
                raise PlaybackOriginMissed('错过零点起播核验，保留录音并停止。')
            if current['timer'][0] not in (0,total):
                error=PlaybackOriginMissed if player['name'] in ('A','B') else RuntimeError
                raise error('起播前计时偏离零点，保留录音并自动恢复本段。')
            def verify_idle():
                _,fresh=self.read_player(current)
                if fresh['timer'][1]!=total:
                    raise RuntimeError('起播时总时长变化，保留录音并停止。')
                if fresh['control']=='pause':raise AlreadyPlaying()
                if fresh['timer'][0] not in (0,total):
                    error=PlaybackOriginMissed if player['name'] in ('A','B') else RuntimeError
                    raise error('起播前计时变化，未重复点击。')
                self.recording_press_origin={'player':player['name'],'current':0,'total':total,
                                             'monotonic':time.monotonic(),'control':fresh['control'],
                                             'observed_before_press':fresh['timer'][0]}
            try:self.click_player(image,current,before_press=verify_idle)
            except AlreadyPlaying:pass
            for _ in range(12):
                self.mouse.wait_observation(.2)
                _,observed=self.read_player(current)
                if observed['timer'][1]!=total:
                    raise RuntimeError('起播时总时长变化，保留录音并停止。')
                if observed['control']=='pause':
                    if (confirmed_playback_start(observed,total) or confirmed_from_press(
                            observed,total,self.recording_press_origin,time.monotonic())):return observed
                    raise PlaybackOriginMissed('错过零点起播核验，保留录音并停止。')
            if attempt<2:
                self.status(current['name']+' 起播未响应：重新定位无遮挡按钮后重试 '+str(attempt+1)+'/2。')
                # find() moves footer-adjacent controls into the safe viewport;
                # all later observations must use the newly acquired anchor.
                image,player=self.find(current['name'])
                if getattr(self,'capture',None) is not None:
                    # Failed attempts are retained separately; do not count
                    # their leading silence as a valid full recording.
                    self.stop_capture()
                    revision=f'{retry_prefix}_{attempt+2}' if retry_prefix else attempt+2
                    self.start_capture(current['name'],revision=revision)
        raise RuntimeError('播放按钮重新定位并重试两次后仍未起播，保留录音；请检查远程播放器。')

    def finish_capture(self,name,total,readings,source='host_loopback_full_replay'):
        """One evidence validator for replay and first-pass native capture."""
        self.stop_capture()
        info=json.loads((self.current_capture_folder/'capture_status.json').read_text())
        if info.get('state')!='saved' or info.get('pcm_peak',0)==0:
            raise RuntimeError('录音未保存或系统输出无声，不能评分。')
        raw=self.current_capture_folder/'whole.wav'
        from conversation_capture_evidence import capture_duration
        seconds,leading=capture_duration(raw,name,total)
        if not total<=seconds-leading<=total+12:
            raise RuntimeError('录音长度与页面完整播放证据不符。')
        shutil.copyfile(raw,self.folder/(name+'.wav'))
        (self.folder/(name+'_playback.json')).write_text(json.dumps(
            {'expected_seconds':total,'recorded_seconds':seconds,'readings':readings,
             'leading_digital_silence_seconds':leading,
             'complete_playback_observed':True,'source':source,
             'boundary_note':'保留起播前及终点观察延迟的上下文；远程音画延迟未独立校准。'},indent=2),encoding='utf-8')
        completed=getattr(self,'completed_player_epochs',{})
        completed[name]=getattr(self.mouse,'interference_count',0)
        self.completed_player_epochs=completed
        if name=='A':
            self.completed_a_scope={'identity':tuple(self.identity),
                'epoch':getattr(self.mouse,'interference_count',None),
                'revision':getattr(self,'player_action_revisions',{}).get('A',0)}

    def reset_for_recording(self,image,player,_retry=0):
        """Pause and seek an already heard interval, never wait out a duplicate."""
        from conversation_listening import timeline_box,seek_target
        anchor=player
        total=player['timer'][1]
        if player['control']=='pause':
            image,player=ConversationAuto.pause_for_recording(self,anchor,check_replay_context=False,finish_near_end=True)
        # pause() can rebind/scroll the player while checking its state. Use
        # that verified layout for seeking and subsequent timer observations.
        anchor=player
        bar=timeline_box(image,player)
        if bar is None:
            # A cancelled seek supplied a transition frame. Reusing that
            # frozen frame recursively caused the Nov27 repeated failures.
            # Read this same player afresh before abandoning its geometry.
            if isinstance(getattr(self,'folder',None),Path):
                cv2.imwrite(str(self.folder/('waveform_reset_unreadable_'+player['name']+'.png')),image)
                from audio_lab.durable_io import write_json
                write_json(self.folder/'waveform_reset_recovery.json',{
                    'player':player,'reason':'no_unique_waveform_in_observed_frame',
                    'strategy':'bounded_fresh_player_reads_then_finish_old_playback'})
            for _ in range(3):
                self.mouse.wait_observation(.15)
                image,current=self.read_player(anchor)
                if current['timer'][1]!=total or current['name']!=anchor['name']:
                    raise RuntimeError('归零重核时播放器或时长变化。')
                player=current
                if player['control']=='pause':
                    image,player=ConversationAuto.pause_for_recording(self,player,check_replay_context=False,finish_near_end=True)
                anchor=player
                bar=timeline_box(image,player)
                if bar is not None:break
            if bar is None:
                self.status(player['name']+' 波形条暂未读清：不猜归零坐标，等待旧播放结束后完整重录本段。')
                return self.finish_old_playback_for_recording(image,player,total)
        seek_observation=[]
        def verify_seek():
            fresh,current=self.read_player(anchor)
            new=timeline_box(fresh,current)
            seek_observation[:]=[(fresh,current)]
            if (current['timer'][1]!=total or current['control']=='pause' or new is None
                    or max(abs(a-b) for a,b in zip(bar,new))>4):
                raise RuntimeError('归零前播放器变化，未继续点击。')
        try:
            self.mouse.click_box(seek_target(bar,0,total),image.shape,before_press=verify_seek)
            self.note_player_action(player['name'])
            getattr(self,'completed_player_epochs',{}).pop(player['name'],None)
            # The hand pointer covers the zero-position playhead after a
            # seek. Park it before verifying fresh waveform pixels.
            from conversation_pointer import playback_ready_point
            point=playback_ready_point(image,player)
            if point is not None:self.mouse.move(point,image.shape,quick=True)
        except RuntimeError as exc:
            if str(exc)!='归零前播放器变化，未继续点击。' or _retry>=2:raise
            # Before-press validation cancelled without mouse-down. Automatic
            # A→B startup can change the player during that short interval.
            # Reobserve the same player and retry from its new verified state.
            self.status(anchor['name']+' 自动起播状态变化：重新核对后继续归零，保留已完成录音。')
            self.mouse.wait(.5)
            # The cancelled before-press check already read this exact player.
            # Searching the whole page again can scroll away and invalidate
            # the just-observed waveform, creating a repeating reset loop.
            fresh,current=seek_observation[-1]
            if current['timer'][1]!=total:raise RuntimeError('归零重核时音频时长变化。')
            return self.reset_for_recording(fresh,current,_retry=_retry+1)
        confirmed=0
        for _ in range(12):
            self.mouse.wait_observation(.2)
            image,player=self.read_player(anchor)
            if player['timer']==(0,total) and player['control']!='pause':
                confirmed+=1
                if confirmed>=2:return image,player
            else:confirmed=0
        # A failed seek is not a reason to abandon the whole active run.
        # Finish the old playback, then the caller records a clean full replay.
        from conversation_drag_rewind import rewind
        dragged=rewind(self,image,player,total)
        if dragged is not None:return dragged
        self.status(anchor['name']+' 归零点击未响应；自动播放至结束后从头录制，不需重新开一轮。')
        image,player=self.find(anchor['name'])
        return self.finish_old_playback_for_recording(image,player,total)

    def finish_old_playback_for_recording(self,image,player,total):
        """A missing seek target never authorizes a guessed waveform click."""
        name=player['name']
        if player['timer'][1]!=total:raise RuntimeError('恢复归零时音频时长变化。')
        if player['timer'][0]<total and player['control']!='pause':
            def still_paused():
                _,fresh=self.read_player(player)
                if fresh['timer'][1]!=total or fresh['control']=='pause':
                    raise RuntimeError('恢复播放前状态变化，未重复点击。')
            self.click_player(image,player,before_press=still_paused)
        self.wait_end(player)
        image,player=self.find(name)
        if player['timer']!=(total,total):raise RuntimeError('旧播放结束状态未核验。')
        return image,player

    @contextmanager
    def recognition_activity(self,image):
        """Keep safe pointer observation alive only during read-only OCR."""
        if not getattr(self,'background_listening',False):
            yield;return
        import threading
        done=threading.Event()
        self.activity_glide(image)
        def tick():
            while not done.wait(1):
                if self.event.is_set():return
                self.activity_glide(image)
        worker=threading.Thread(target=tick,daemon=True)
        worker.start()
        try:yield
        finally:
            done.set();worker.join(timeout=.1)

    def activity_glide(self,image=None):
        if not getattr(self,'background_listening',False):return
        if not getattr(self,'waiting_motion_enabled',False):return
        glide=getattr(self.mouse,'observation_glide',None)
        if not callable(glide):return
        if self.event.is_set():return
        now=time.monotonic()
        if now<getattr(self,'next_activity_glide',0):return
        self.next_activity_glide=now+4
        self.wait_motion_side=not getattr(self,'wait_motion_side',False)
        try:
            if image is None:image=self.grab(self.hwnd)[0]
            glide((image.shape[1]*.94,image.shape[0]*.5+
                   (14 if self.wait_motion_side else -14)),image.shape)
        except (RuntimeError,OSError):
            pass  # Optional motion cannot hold up inference or acquire focus.

    def model_wait_motion(self):
        self.activity_glide()

    def save_replay_progress(self,progress):
        from audio_lab.durable_io import write_json
        write_json(self.folder/'replay_progress.json',progress)

    def verify_replay_identity(self):
        # Repeated short segments on an unchanged bound page need no full-page
        # OCR or trip to the header. Input guards still detect manual takeover.
        if callable(getattr(self,'grab',None)):
            image=self.grab(self.hwnd)[0]
            if self.same_identity_pixels(image):
                self.replay_revision=self.mouse.interference_count
                return
        for attempt in range(3):
            image,lines,_=self.top()
            observed=question_marker(lines)
            if not marker_matches(self.identity,observed):
                reader=getattr(self.detector,'read_question_marker',None)
                if callable(reader):observed=reader(image,fresh=True)
            if marker_matches(self.identity,observed):break
            if dict(observed or ()).get('prompt') and dict(observed)['prompt']!=dict(self.identity).get('prompt'):
                raise RuntimeError('复听前题号不一致，保留当前录音与评价。')
            if attempt==2:raise RuntimeError('复听前题号仍无法读清；评价已保留，未使用旧坐标。')
            self.mouse.wait(.3)
        self.replay_revision=self.mouse.interference_count

    def publish_review(self):
        path=self.folder/'conversation_review.json'
        if not path.exists():return
        result=json.loads(path.read_text(encoding='utf-8'))
        timing=self.folder/'pipeline_timing.json'
        seconds=getattr(self,'model_elapsed_seconds',None)
        if seconds is None and timing.exists():seconds=json.loads(timing.read_text(encoding='utf-8')).get('total_seconds')
        from conversation_result_preview import rationale_preview
        self.send('conversation_result',{'judgments':result['judgments'],'report':str(path),'model_seconds':seconds,
            'rationale_preview':rationale_preview(result),
            'required_keys':result.get('task_profile',{}).get('required_answers',list(result['judgments']))})

    def guard_replay_action(self):
        process=getattr(self,'analysis_process',None)
        if (getattr(self,'rationale_short_listening',False) and not getattr(self,'replay_settling',False)
                and process is not None and process.poll() is not None):
            raise AnalysisResultReady('模型已完成，停止安排短听并接续回填。')
        if self.replay_interrupted or (self.replay_revision is not None and
                self.mouse.interference_count!=self.replay_revision):
            raise ReplayInterference('复听期间检测到人工接管，停止旧坐标操作。')

    def recover_replay_interference(self):
        self.status('检测到鼠标操作：等待停稳，重新核对原题后恢复当前复听区间。')
        self.mouse.check()
        self.verify_replay_identity()
        active=self.replay_driver.active
        if active is not None:
            self.replay_driver.queue.insert(0,active['action'])
            self.replay_driver.active=None
        self.replay_driver.progress()

    def load_source_replay_plan(self):
        if getattr(self,'background_listening',False):return
        if not getattr(self,'web_replays',True):return
        if self.source_replays_added:return
        path=self.folder/'source_evidence_ready.json'
        if not path.exists():return
        from conversation_listening import suspicious_replays
        evidence=json.loads(path.read_text(encoding='utf-8'))
        # Capture timing has not independently calibrated remote audiovisual
        # delay. Keep the precise audio cue, but replay from zero on the page.
        self.replay_driver.extend(suspicious_replays(evidence,self.durations))
        self.source_replays_added=True

    def analysis_tick(self):
        process=getattr(self,'analysis_process',None)
        if getattr(self,'rationale_short_listening',False) and process is not None and process.poll() is not None:return
        if (getattr(self,'rationale_short_listening',False) and self.replay_interrupted
                and not self.resume_analysis_listening()):return
        if getattr(self,'folder',None) is not None:
            now=time.monotonic()
            if now>=getattr(self,'next_cpu_progress_status',0):
                self.next_cpu_progress_status=now+8
                try:
                    progress=json.loads((self.folder/'analysis_progress.json').read_text(encoding='utf-8'))
                    if progress.get('phase')=='direct_audio_notes':
                        count=(' · '+str(progress['completed_sections'])+'/'+str(progress['total_sections'])+' 段已完成'
                               if 'total_sections' in progress else '')
                        device='CPU' if getattr(self,'cpu_audio_review',False) else 'GPU'
                        self.status(device+' 模型正在分析已录音频 '+str(progress['recording'])+'：'+
                            str(round(progress['start'],1))+'–'+str(round(progress['end'],1))+' 秒'+count+'；随后生成本题选择和理由。')
                    elif progress.get('phase')=='overall_delivery_reasoning':
                        self.status('录音分段分析完成，正在比较 A/B 并生成本题 rationale；顺序 '+ '/'.join(progress.get('order',[])))
                    elif progress.get('phase')=='stronger_audio_comparison':
                        self.status('原判断待复核，正在用更大音频模型完整对比 '+ '/'.join(progress.get('order',[]))+'；随后生成 1–2 句本题理由。')
                    elif progress.get('phase')=='conflict_fact_audit':
                        self.status('评分出现冲突：正在核对正负表达依据，保留本题录音，不重复录音。')
                    elif progress.get('phase')=='conflict_evidence_recheck':
                        self.status('正在复核冲突评分：'+str(progress.get('criterion',''))+'，顺序 '+ '/'.join(progress.get('order',[]))+'；一致后才生成理由。')
                    elif progress.get('phase')=='five_field_reasoning':
                        self.status('完整录音分析已完成，正在按本题表单生成评分：'+str(progress.get('criterion','')))
                    elif progress.get('phase')=='five_field_source_analysis':
                        self.status('正在生成本题要求的真人／AI 判断；不从自然度推断来源。')
                except (OSError,ValueError,KeyError,TypeError):pass
        if getattr(self,'background_listening',False):
            self.load_judgment_replay_plan()
            if (getattr(self,'rationale_short_listening',False) and not self.replay_interrupted
                    and not self.replay_driver.pending):
                from conversation_listening import background_replays
                self.background_listening_round=getattr(self,'background_listening_round',0)+1
                self.replay_driver.extend(background_replays(self.durations,self.background_listening_round,
                    rng=self.rationale_listening_rng))
            # UI work is serialized: finish the optional short listens before
            # scrolling to prefetch the form. The model reads immutable WAVs.
            if self.replay_driver.pending and not self.replay_interrupted:
                old_limit=getattr(self.mouse,'context_wait_seconds',None)
                self.mouse.context_wait_seconds=2.5
                try:self._analysis_tick()
                except RuntimeError as exc:
                    self.suspend_analysis_listening(exc)
                finally:self.mouse.context_wait_seconds=old_limit
                return
            from conversation_form_prefetch import prepare
            from conversation_form import KEYS
            try:prepare(self,KEYS)
            except RuntimeError:
                if self.event.is_set():raise
            self.model_wait_motion()
            return  # No replay/scroll race; optional motion only in safe space.
        self.model_wait_motion()
        if not getattr(self,'background_listening',False):
            return self._analysis_tick()
        old_limit=getattr(self.mouse,'context_wait_seconds',None)
        self.mouse.context_wait_seconds=2.5
        try:self._analysis_tick()
        except RuntimeError as exc:
            # Extra listening yields to manual control; model completion must
            # never depend on acquiring the mouse for this optional phase.
            self.replay_interrupted=True
            self.status('并行短听已让出鼠标，后台模型继续：'+str(exc))
        finally:self.mouse.context_wait_seconds=old_limit

    def _analysis_tick(self):
        if not getattr(self,'web_replays',True):
            # Analysis of immutable recordings needs neither focus nor input.
            # Waiting for mouse stillness here can hide a finished model result.
            return
        self.load_source_replay_plan()
        self.load_judgment_replay_plan()
        if self.replay_interrupted:return
        if self.mouse.check_observation():
            if self.replay_revision is None and self.replay_driver.active is None:
                # Movement during recording must not permanently cancel the
                # NEXT phase. Wait for focus/stillness, then verify this same
                # question before acquiring any replay coordinates.
                self.status('首听已保存；等待鼠标停稳并重新核对题号后进入复听，后台模型继续。')
                self.verify_replay_identity()
                return
            self.recover_replay_interference()
            return
        if self.replay_driver.pending:
            try:
                self.replay_driver.tick()
                active=self.replay_driver.active
                if active is not None and active['phase']=='playing':
                    self.last_player=active['anchor']
                    self.model_wait_motion()
            except AnalysisResultReady:
                return  # wait_for_model will publish the result and settle playback.
            except ReplayInterference:
                # Input can happen inside click_box's stillness wait, after
                # the tick's initial check. Discard its coordinates and rebind.
                self.recover_replay_interference()
            except RuntimeError as exc:
                if getattr(self,'rationale_short_listening',False):
                    self.suspend_analysis_listening(exc)
                else:
                    self.replay_error=str(exc);self.replay_interrupted=True
                    self.status('网页复听未通过核验：'+str(exc)+'；后台模型继续，停止评分与提交。')
                    try:self.replay_driver.stop()
                    except RuntimeError:pass
        else:self.model_wait_motion()

    def suspend_analysis_listening(self,exc):
        self.replay_error=str(exc);self.replay_interrupted=True
        self.listening_retry_at=time.monotonic()+2
        from audio_lab.durable_io import write_json
        if isinstance(getattr(self,'folder',None),Path):
            write_json(self.folder/'analysis_listening_interruption.json',{
                'identity':self.identity,'error':str(exc),'type':type(exc).__name__,
                'resume_after_context_returns':True,'result_ready_cancels_retry':True})
            image=self.grab(self.hwnd)[0]
            cv2.imwrite(str(self.folder/'analysis_listening_interruption.png'),image)
        now=time.monotonic()
        previous=getattr(self,'last_listening_error_status',None)
        if previous is None or previous[0]!=str(exc) or now-previous[1]>=15:
            self.status('分析期间网页短听暂时中断：'+str(exc)+'；正在恢复网页短听，结果就绪立即接填选。')
            self.last_listening_error_status=(str(exc),now)

    def resume_analysis_listening(self):
        """Recover foreground listening without silently disabling it forever."""
        if time.monotonic()<getattr(self,'listening_retry_at',0):return False
        self.listening_retry_at=time.monotonic()+2
        if self.event.is_set() or self.mouse.check_observation():return False
        process=getattr(self,'analysis_process',None)
        if process is not None and process.poll() is not None:return False
        old_limit=getattr(self.mouse,'context_wait_seconds',None)
        self.mouse.context_wait_seconds=2.5
        try:
            self.mouse.check()
            self.verify_replay_identity()
            self.replay_interrupted=False
            active=self.replay_driver.active
            # An interrupted segment may still be playing. Settle it before
            # restarting its queued interval; never assume playback stopped.
            if active is not None:
                action=active['action']
                self.replay_driver.stop()
                self.replay_driver.queue.insert(0,action)
            return True
        except AnalysisResultReady:
            return False
        except RuntimeError as exc:
            self.suspend_analysis_listening(exc)
            return False
        finally:self.mouse.context_wait_seconds=old_limit

    def finish_replays(self,deadline):
        if getattr(self,'background_listening',False):
            self.replay_driver.queue.clear()
            # Settle our own playback before scrolling/filling. Never mark an
            # interrupted interval as a completed listen.
            if self.replay_driver.active is not None:
                # Ready results take priority. Pause only a still-owned replay
                # using fresh player pixels; never restart a long identity/OCR
                # cycle or acquire focus merely to finish optional listening.
                old_limit=getattr(self.mouse,'context_wait_seconds',None)
                self.mouse.context_wait_seconds=2.5
                try:
                    if self.replay_interrupted and getattr(self,'rationale_short_listening',False):
                        raise RuntimeError('网页短听被接管，当前暂停状态未确认。')
                    if not self.replay_interrupted:
                        stop=getattr(self.replay_driver,'stop_fast',self.replay_driver.stop)
                        stop()
                except RuntimeError as exc:
                    if getattr(self,'rationale_short_listening',False):
                        raise RuntimeError('网页短听暂停尚未核验，分析结果已保留，未继续填选。') from exc
                    self.status('可选复播已让出前台，完整录音评价继续回填：'+str(exc))
                finally:
                    self.mouse.context_wait_seconds=old_limit
                    if not getattr(self,'rationale_short_listening',False):self.replay_driver.active=None
            self.replay_driver.progress()
            self.status('模型进程已结束，正在核验判断是否完整；通过后再回填。')
            return
        self.load_source_replay_plan()
        self.load_judgment_replay_plan()
        if self.replay_interrupted:raise RuntimeError(self.replay_error or '人工操作中断了复听；保留分析结果。')
        while self.replay_driver.pending:
            if self.replay_interrupted:raise RuntimeError('人工操作中断了复听；保留分析结果，不进入评分。')
            if self.event.is_set():raise RuntimeError('已取消复听。')
            if time.monotonic()>deadline:raise RuntimeError('复听总预算用完，保留结果，不跳过未完成复听提交。')
            self.analysis_tick()
            self.event.wait(.15)
        self.status('完整录音分析已完成，准备下滚到评分区。'
            if not getattr(self,'web_replays',True) else 'A/B 短听、长听及已安排的疑点复听均已核验完成。')

    def load_judgment_replay_plan(self):
        if getattr(self,'rationale_short_listening',False):return
        if not getattr(self,'web_replays',True):return
        if getattr(self,'judgment_replays_added',False):return
        path=self.folder/'review_replay_requests.json'
        if not path.exists():return
        if getattr(self,'background_listening',False):
            from conversation_listening import requested_short_replays
            self.replay_driver.extend(requested_short_replays(json.loads(path.read_text(encoding='utf-8')),self.durations))
            self.judgment_replays_added=True
            return
        from conversation_listening import judgment_replays
        self.replay_driver.extend(judgment_replays(json.loads(path.read_text(encoding='utf-8')),self.durations))
        self.judgment_replays_added=True

    def configure_rationale_short_listening(self):
        """Enable paired waiting-time listens only for this bound rationale form."""
        try:
            observed=json.loads((self.folder/'question_instructions.json').read_text(encoding='utf-8'))
            enabled=(observed.get('schema_guard_complete') is True and observed.get('rationale_required') is True
                     and dict(observed.get('identity',()))==dict(self.identity))
        except (OSError,ValueError,TypeError):return False
        if not enabled:return False
        from conversation_listening import background_replays
        from conversation_replay import ReplayDriver
        import random
        self.background_listening=True;self.web_replays=True;self.rationale_short_listening=True
        self.background_listening_round=0
        self.rationale_listening_rng=random.Random()
        actions=background_replays(self.durations,rng=self.rationale_listening_rng)
        from dataclasses import replace
        actions=[replace(a,start=0.,end=round(a.end-a.start,2)) for a in actions]
        self.replay_driver=ReplayDriver(self,actions,short_pause_rng=self.rationale_listening_rng)
        from audio_lab.durable_io import write_json
        write_json(self.folder/'listening_plan.json',{'actions':[a.to_dict() for a in actions],
            'random_positions':True,'first_round_from_start':True,'segment_seconds':[3,7],'pause_seconds':[.4,1.2],
            'stop_on_model_ready':True,'affects_model_judgments':False,'source':'webpage_players'})
        self.status('分析期间持续在网页交替短听 A、B，每段 3–7 秒；结果就绪立即停止短听并接续填选与理由。')
        return True

    def analyze_and_fill(self,resume=None):
        """Shared full-form analysis after verified A/B (and optional references)."""
        from conversation_form import checked_screen,fill_and_submit
        from model_process import wait_for_model
        from conversation_form_prefetch import prepare
        from conversation_form import KEYS
        prepare(self,KEYS)
        if not isinstance(getattr(self,'prefetched_form',None),tuple):
            raise RuntimeError('完整评分表尚未核验，保留录音；未启动旧题型分析或套用旧答案。')
        if getattr(self,'v2_enabled',False) and [r['key'] for r in self.prefetched_form[1]['rows']]!=['overall']:
            raise RuntimeError('v2 实际表单包含其他独立维度，与候选题型冲突；保留录音，不套用单项答案。')
        self.mark_phase('analysis')
        # Freeze the already observed transcript before optional UI replay
        # or form-prefetch observations replace last_observation.json.
        observed_path=self.folder/'last_observation.json'
        if observed_path.exists():
            (self.folder/'rationale_transcript_observation.json').write_bytes(observed_path.read_bytes())
        if not (self.folder/'rationale_transcript_observation.json').exists():
            from conversation_form_prefetch import ensure_analysis_observation
            ensure_analysis_observation(self)
        from conversation_listening import initial_replays
        from conversation_listening import background_replays
        from conversation_replay import ReplayDriver
        # Complete recordings are already consumed by the local analysis.
        # Extra webpage listening is opt-in, not a gate before any result.
        actions=(background_replays(self.durations) if self.background_listening else
                 initial_replays(self.durations) if self.web_replays else [])
        self.replay_driver=ReplayDriver(self,actions)
        if resume and (self.folder/'restored_replays.json').exists():
            from conversation_resume import restore_completed_replays
            self.load_source_replay_plan();self.load_judgment_replay_plan()
            restored=restore_completed_replays(self.replay_driver,
                json.loads((self.folder/'restored_replays.json').read_text(encoding='utf-8')),self.durations)
            self.status('已恢复同题已核验完成的 '+str(len(restored))+' 段复听；未完成的区间仍会执行。')
        from audio_lab.durable_io import write_json
        write_json(self.folder/'listening_plan.json',{'durations':self.durations,
            'base_actions':[a.to_dict() for a in self.replay_driver.queue],
            'extra_replay_limit_per_player':2,'judgment_recheck_limit':1,'total_review_budget_seconds':420})
        self.replay_driver.progress()
        review_deadline=time.monotonic()+420
        self.status('完整录音已保存：后台分析，同时短复听 A/B，再定位评分区；结果就绪后核验回填。'
            if self.background_listening else '完整首听已保存：正在准备后台分析与网页短听。'
            if not self.web_replays else '完整首听已保存：后台分析，同时依次进行 A 短听、B 短听、A 长听、B 长听。')
        resume_overall_completion=False
        resume_gpu_reanalysis=False
        if resume:
            from audio_lab.overall_delivery_review import needs_completion
            cached=json.loads((self.folder/'conversation_review.json').read_text(encoding='utf-8'))
            resume_gpu_reanalysis=bool(getattr(self,'gpu_required',False) and cached.get('inference_device')!='cuda')
            resume_overall_completion=resume_gpu_reanalysis or needs_completion(self.folder,cached)
        if resume and not resume_overall_completion:
            # Today’s bound rationale policy supersedes the old mandatory
            # short+long replay switch. A ready restored result starts no
            # additional listening; finish_replays clears its waiting queue.
            self.configure_rationale_short_listening()
            self.publish_review()
            self.finish_replays(review_deadline)
        else:
          # Bind this question's actual form before choosing an audio
          # pipeline. Long transcript panels can hide every rating label.
          from conversation_form_prefetch import prepare
          from conversation_form import KEYS
          try:prepare(self,KEYS)
          except RuntimeError:
              if self.event.is_set():raise
          self.configure_rationale_short_listening()
          with (self.folder/'judge.log').open('a' if getattr(self,'v2_enabled',False) else 'w',encoding='utf-8') as log:
            command=[str(ROOT/'audio_lab/.venv_gpu/Scripts/python.exe'),str(ROOT/'audio_lab/conversation_pipeline.py'),str(self.folder)]
            inference_seconds=900  # Sequential, resource-limited inference.
            if getattr(self,'cpu_audio_review',False) is True:
                from audio_lab.cpu_delivery_notes import inference_budget
                inference_seconds=inference_budget(self.durations)
                command=[str(ROOT/'audio_lab/.venv/Scripts/python.exe'),'-m','audio_lab.cpu_delivery_notes',str(self.folder)]
                self.status('CPU 完整音频听评中；按 A/B 全部时长分段分析，结果就绪后继续在线复核和回填。')
            if getattr(self,'cpu_audio_review',False) is not True:
                if self.allow_candidate_auto_submit:command.append('--best-effort')
                if getattr(self,'direct_audio_review',False):command.append('--direct-audio-notes')
            if resume_overall_completion and not resume_gpu_reanalysis:
                runtime=ROOT/('audio_lab/.venv/Scripts/python.exe' if getattr(self,'cpu_audio_review',False) else 'audio_lab/.venv_gpu/Scripts/python.exe')
                command=[str(runtime),'-m','audio_lab.overall_delivery_review',str(self.folder),'--device',
                         'cpu' if getattr(self,'cpu_audio_review',False) else 'cuda']
                self.status('同题录音和听评笔记已恢复，仅补齐总体选择、理由及必要检查，不重新录音。')
            model_started=getattr(self,'v2_model_started',time.monotonic())
            from resource_limits import limited_command,worker_environment
            process=getattr(self,'v2_prestarted_process',None)
            if process is None:
                process=subprocess.Popen(limited_command(command),env=worker_environment(),
                                         cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.analysis_process=process
            self.send('conversation_model',getattr(process,'pid',None))
            from worker_watch import bounded_wait
            with bounded_wait('conversation_audio_inference_and_replay',inference_seconds+60):
                try:
                    wait_for_model(process,self.event,timeout=inference_seconds,on_tick=self.analysis_tick)
                except RuntimeError as exc:
                    failure=self.folder/'pipeline_failure.json'
                    if process.poll() is not None and process.returncode and failure.exists():
                        detail=json.loads(failure.read_text(encoding='utf-8')).get('error')
                        if detail:raise RuntimeError('模型分析停止：'+detail) from exc
                    raise
                finally:
                    try:
                        if getattr(self,'rationale_short_listening',False):
                            self.replay_driver.queue.clear()
                            if getattr(self,'v2_enabled',False):self.replay_driver.active=None
                            else:self.replay_driver.stop_fast()
                    finally:self.analysis_process=None
                self.model_elapsed_seconds=time.monotonic()-model_started
                write_json(self.folder/'model_timing.json',{'total_seconds':self.model_elapsed_seconds,
                    'includes_worker_startup_and_gpu_wait':True,'excludes_recording':True})
                self.publish_review()
                self.finish_replays(review_deadline)
        result=json.loads((self.folder/'conversation_review.json').read_text(encoding='utf-8'))
        overall_review=result.get('overall_delivery_review')
        if overall_review and overall_review.get('state')!='ready':
            from conversation_rationale import PreferenceReviewBlocked
            raise PreferenceReviewBlocked('总体偏好尚无可靠结论：'+str(overall_review.get('error') or '缺少可核验的总体选择和理由')+
                '；尚未填写理由或提交，本题录音已保留。')
        if overall_review:
            from audio_lab.overall_delivery_review import load_review
            if load_review(self.folder,result) is None:
                from conversation_rationale import RationaleBlocked
                raise RationaleBlocked('总体听评结果与当前题号、录音、笔记或版本不匹配；未填写理由或提交。')
        if result.get('direct_audio_listening') is True:
            self.direct_audio_review=True
        if result.get('five_field_review'):
            from audio_lab.five_field_review import load_review
            if load_review(self.folder,result) is None:
                from conversation_rationale import RationaleBlocked
                missing=[k for k,v in result['judgments'].items() if v.get('judgment')=='Unknown']
                raise RationaleBlocked('本题各项听评尚无完整一致结论或录音绑定已变化：'+','.join(missing)+'；保留本题，不重录或重复提交。')
        report_path=self.folder/'conversation_review.json'
        if self.allow_candidate_auto_submit:
            from conversation_best_effort import complete_candidates
            result,estimated=complete_candidates(result,self.folder)
            if estimated:
                from audio_lab.durable_io import write_json
                report_path=self.folder/'best_effort_review.json'
                write_json(report_path,result)
                self.status('按已授权的大概判断补齐不确定项（低置信度）：'+
                            json.dumps({k:v['judgment'] for k,v in estimated.items()},ensure_ascii=False))
        self.mark_phase('locate_form')
        from conversation_result_preview import rationale_preview
        self.send('conversation_result',{'judgments':result['judgments'],'report':str(report_path),
            'rationale_preview':rationale_preview(result),
            'model_seconds':getattr(self,'model_elapsed_seconds',None),
            'required_keys':result.get('task_profile',{}).get('required_answers',list(result['judgments']))})
        from conversation_form import KEYS
        from conversation_schema import KNOWN
        answers={key:item['judgment'] for key,item in result['judgments'].items()
            if key in KNOWN and item.get('judgment') in
            ({'真人','AI'} if key.startswith('human_') else {'A','B','Both Good','Both Bad'})}
        label=('已验证模型判断：' if result.get('validated_for_live_auto_submit') is True
               else '模型候选（独立听评未验证）：')
        self.status(label+json.dumps(answers,ensure_ascii=False))
        # The player layout was already bound. Returning to the badge
        # must not OCR the whole transcript again after every inference.
        # Share the existing bounded identity recovery used by reference
        # tasks; one missing badge after a scroll is not a changed question.
        from conversation_reference import verify_reference_identity
        identity_image=verify_reference_identity(self)
        # On this task the complete rating card precedes the short
        # "Cannot evaluate" footer. Move there once, then verify every
        # row from pixels instead of re-OCRing several partial views.
        if not getattr(self,'v2_enabled',False):self.scroll_page(identity_image,down=True,notches=18)
        self.mouse.wait(.25)
        from conversation_form_prefetch import reuse
        bound=reuse(self)
        for _ in range(15 if bound is None else 0):
            image,form_lines,_=self.observe()
            self.status('正在定位完整评分区并核对本题实际要求的选项。')
            try:
                from conversation_form import observed_screen
                if getattr(self,'v2_enabled',False):
                    from v2_form_binding import read as read_v2
                    previous=self.prefetched_form[1] if isinstance(getattr(self,'prefetched_form',None),tuple) else None
                    screen=read_v2(self.detector,image,previous)
                else:screen=observed_screen(image,form_lines)
                if screen is None:
                    # A full-frame pass can miss faint compact-form text.
                    # Try actual native rating pixels before scrolling the
                    # same already-visible card again.
                    screen=observed_screen(image,self.detector.rating_lines(image))
                if screen is None:
                    from rating_reader import dimension_key
                    labels={dimension_key(text) for _,text,score in form_lines if score>=.8}
                    if not labels.intersection(KEYS):
                        raise RuntimeError('评分区尚未完整进入画面。')
                    screen=checked_screen(self.detector,image)
                bound=(image,screen); break
            except RuntimeError as exc:
                with (self.folder/'form_location_retries.jsonl').open('a',encoding='utf-8') as out:
                    out.write(json.dumps({'error':str(exc),'lines':[text for _,text,score in form_lines if score>=.8]},ensure_ascii=False)+'\n')
                from rating_reader import dimension_key
                visible={dimension_key(text) for _,text,score in form_lines if score>=.8}
                lower_rows={'human_a','human_b'}<=visible
                if getattr(self,'v2_enabled',False):
                    from v2_form_navigation import action
                    direction=action(self.detector.rating_lines(image),default=not lower_rows)
                    self.log('result_form_navigation',direction=direction,error=str(exc))
                    if direction=='read':self.mouse.wait_observation(.2);continue
                    self.scroll_page(image,down=direction=='down',notches=2 if direction=='up' else 3)
                else:self.scroll_page(image,down=not lower_rows,notches=2 if lower_rows else 3)
        if bound is None:raise RuntimeError('评分页未完整识别。')
        if len(bound[1]['rows'])>1 and 'rationale_required' not in bound[1]:
            from conversation_form import bind_rationale_requirements
            bind_rationale_requirements(bound[1],self.detector.rating_lines(bound[0]))
        from audio_lab.soft_preference import reconcile_late_form
        if bound[1].get('overall_only') and result.get('reasoning_profile')=='independent_recording_rubrics':
            self.status('已确认单项表单：按本题已有同句差异形成轻微偏好，粗分相同不再直接判平局。')
            result=reconcile_late_form(self.folder,result,bound[1],authorized=self.allow_candidate_auto_submit)
        from conversation_comment_writer import listening_review
        reviewed=listening_review(self.folder,result)
        if reviewed:
            from conversation_rationale import review_signature
            self.applied_rationale_review_signature=review_signature(self.folder)
            from conversation_form import apply_listening_review
            result,answers=apply_listening_review(result,answers,reviewed)
            self.status(('本地听评依据与录音、题号一致，采用总体选择：' if reviewed.get('basis')=='local_delivery_evidence_review'
                         else '本题听评与录音、题号一致，采用总体选择：')+reviewed['choice'])
        if bound[1].get('overall_only') is True:
            self.delivery_only_form=True
            from conversation_form import overall_form_answers
            answers=overall_form_answers(result,answers,bound[1])
            self.status('按本题实际要求形成总体偏好：'+json.dumps(answers,ensure_ascii=False))
        from conversation_form import automatic_submission_allowed
        manual=not self.submit or not automatic_submission_allowed(result,answers,bound[1],
            allow_candidates=self.allow_candidate_auto_submit)
        if manual:
            if reviewed and reviewed.get('basis')=='local_delivery_evidence_review':
                reason=reviewed.get('quality_validation',{}).get('reason')
                self.status('本地听评已形成总体选择和理由；'+('专项音频检查不可用' if reason=='targeted_phrase_audio_check_unavailable'
                            else '此版本尚未通过内部验证')+'，仅回填供确认，不会自动提交。')
            else:self.status(('在线听评已给出本题选择，正在核对并回填。' if reviewed else
                         '本题等待在线听评补全，录音已保留。') if getattr(self,'agent_assisted_submit',False)
                        else '本题网页要求的评分仍有未核验项，先保留有效推荐，等待核对。')
        from audio_lab.durable_io import write_json
        write_json(self.folder/'submission_schema.json',{'required_keys':[r['key'] for r in bound[1]['rows']],
            'single_narrator':bound[1].get('single_narrator',False),'auto_submit':not manual,
            'result_state':result.get('state'),'answers_present':list(answers),
            'excluded_keys':[k for k in result['judgments'] if k not in {r['key'] for r in bound[1]['rows']}]})
        cv2.imwrite(str(self.folder/'before_fill.png'),bound[0])
        self.mark_phase('fill')
        def manual_conflict():
            nonlocal manual
            manual=True
            if reviewed and reviewed.get('basis')=='local_delivery_evidence_review':
                from conversation_rationale import RationaleBlocked
                raise RationaleBlocked('网页现有总体选择与本地听评结论不同，已保留原选择；未填写不匹配的理由或提交。')
            self.status('现有选择与候选不同，保留该选项并交由在线代理核对。' if getattr(self,'agent_assisted_submit',False)
                        else '已检测到人工选择，保留该选项并继续填写其他项，等待你确认提交。')
        def attempt():
            if not self.submit:
                raise RuntimeError('现场测试：本题评分已自动判断并回填核验；已停在真实提交前。')
            path=self.folder/'submit_attempt.json'
            with path.open('x',encoding='utf-8') as out:
                json.dump({'answers':answers,'outcome':'unknown','question':self.identity},out,ensure_ascii=False,indent=2)
            self.mark_phase('submit')
        from conversation_form import fill_with_recovery
        from conversation_rationale import complete as complete_rationale
        message=fill_with_recovery(self.detector,lambda:self.grab(self.hwnd)[0],self.mouse,bound,answers,attempt,
                                submit=not manual,allow_partial=manual,diagnostics=self.folder,fast=True,
                                on_manual_conflict=manual_conflict,on_recovery=self.status,
                                before_ready=lambda image,screen:complete_rationale(self,result,answers,image,screen))
        if manual and bound[1].get('overall_only') and 'overall' not in answers:
            message='本题总体偏好尚未可靠判定；完整录音和分析已保留，正在等待复核，不代表已填写或提交。'
        # Keep the actual fill/submit outcome. Agent-assisted mode alone
        # does not prove that any choice or rationale has been entered.
        self.status(message)
        if manual:
            if self.replay_driver is not None:
                self.replay_driver.stop()
                self.replay_driver=None
            self.stop_capture()
            self.prepare_online_review_wait(answers,[row['key'] for row in bound[1]['rows']])
            self.send('conversation_result',{'judgments':result['judgments'],
                'report':str(self.folder/'conversation_review.json'),'manual_submit_required':True,
                'required_keys':[r['key'] for r in bound[1]['rows']],
                'answers_present':list(answers),
                'rationale_verified':getattr(self,'rationale_filled_verified',False)})
            return self.wait_for_manual_submit()
        return self.wait_for_manual_submit(after_automatic_submit=True)

    def complete_resume_page_playback(self,initial=None):
        """Finish the current page before reusing any archived audio/result."""
        self.ensure_listening_started(initial)
        totals={}
        class AlreadyRunning(RuntimeError):pass
        for name in ('A','B'):
            image,player=self.find(name)
            elapsed,total=player['timer'];totals[name]=total
            complete=player.get('heard_full') or (elapsed==total and player['control']!='pause')
            if not complete:
                if player['control']!='pause' and elapsed<total:
                    def still_idle():
                        _,fresh=self.read_player(player)
                        if fresh['name']!=name or fresh['timer'][1]!=total:
                            raise RuntimeError('恢复首听时播放器或时长变化，未点击。')
                        if fresh['control']=='pause':raise AlreadyRunning()
                    try:self.click_player(image,player,before_press=still_idle)
                    except AlreadyRunning:pass
                self.status('同题恢复：先完成网页 '+name+' 当前播放，再核验旧录音与分析。')
                self.wait_end(player)
                image,player=self.find(name)
                if player['timer'][1]!=total or not (player.get('heard_full') or
                        player['timer']==(total,total) and player['control']!='pause'):
                    raise RuntimeError('恢复首听尚未观察到完整播放，未使用旧分析。')
            if player['control']=='pause':
                ConversationAuto.pause_for_recording(self,player,check_replay_context=False)
        self.durations.update(totals)
        if isinstance(getattr(self,'folder',None),Path):
            from audio_lab.durable_io import write_json
            write_json(self.folder/'resume_page_playback.json',{'identity':self.identity,
                'totals':totals,'page_playback_complete':True,'archive_validation_still_required':True})

    def run(self):
        from conversation_form import checked_screen, fill_and_submit
        from model_process import wait_for_model
        from audio_lab.conversation_judge import MODEL
        try:
            self.mark_phase('identify')
            if not (MODEL/'source.json').exists():
                raise RuntimeError('自动听评模型尚未准备完成。')
            self.status('自动对话评估：核对题号和两个播放器。')
            # Start the initial scan at the top. Scanning the bottom first
            # only to scroll up was a second full transcript OCR pass.
            # top() first checks the visible header and A; scroll only when
            # that evidence is missing, rather than unconditionally wheeling.
            from conversation_fast_start import reference_start_view
            initial=reference_start_view(self) if getattr(self,'fast_reference_start',False) else None
            if initial is None and getattr(self,'reference_start_blocked',False):
                raise RuntimeError('参考声音题已确认，但局部播放器尚未核验完整；已保存快速识别退出原因和画面，不再反复整页查找。')
            image,lines,initial_players=initial if initial is not None else self.top()
            require_task_page(lines)
            self.identity=question_marker(lines)
            from conversation_reference import is_reference_task,run_reference,complete_reference_identity
            reference_task=is_reference_task(lines)
            identity_lines=lines
            expected=getattr(self,'expected_start_identity',())
            self.identity_patch=getattr(self,'expected_start_patch',None)
            reader=getattr(self.detector,'read_question_marker',None)
            if expected and (marker_matches(expected,self.identity) or self.same_identity_pixels(image)):
                self.identity=expected
            elif callable(reader):
                # A partial whole-page read is not a bound identity. In the
                # Nov 11 failure the badge icon became a leading "9" and
                # "Run" became "Rum"; accepting that Prompt prevented every
                # later playback confirmation despite actual audio progress.
                self.identity,identity_lines=read_start_identity(self.detector,image,lines)
            self.identity=self.pin_saved_identity_pixels(image,self.identity)
            if reference_task and not complete_reference_identity(self.identity):
                cv2.imwrite(str(self.folder/'identity_failure.png'),image)
                raise RuntimeError('参考声音题的完整 Prompt/Run 未读清，未绑定截断题号。')
            self.bind_identity_pixels(image,identity_lines)
            # These layouts were decoded from this exact frozen frame before
            # the badge was bound. Bind them to its now-confirmed identity;
            # do not throw them away and OCR the same page again.
            for name,saved in getattr(self,'player_pixel_cache',{}).items():
                if not saved['identity'] and np.array_equal(saved['frame'],image):
                    saved['identity']=tuple(self.identity)
                    clock=getattr(self,'player_clock_templates',{}).get(name)
                    if clock is not None:clock['identity']=tuple(self.identity)
            if getattr(self,'player_pixel_cache',{}):self.player_layout_identity=tuple(self.identity)
            if not {'prompt','run'}<=dict(self.identity).keys():
                raise RuntimeError('没有读到完整稳定题号，停止以免串题。')
            (self.folder/'identity.json').write_text(json.dumps(self.identity),encoding='utf-8')
            if getattr(self,'resume_identity_pixel_evidence',None):
                (self.folder/'identity_ocr_conflict.json').write_text(json.dumps(self.resume_identity_pixel_evidence,indent=2),encoding='utf-8')
            if reference_task:
                # Reuse this bound first-page read for the explicit persona
                # rubric instead of OCRing the same screenshot again.
                self.reference_header_lines=lines
                self.reference_initial_view=(image,lines,initial_players)
                return run_reference(self,initial_image=image)
            from conversation_form_prefetch import prepare
            from conversation_form import KEYS
            from conversation_task_profile import no_reference_start_profile
            listen_first=no_reference_start_profile(lines)
            if (not listen_first and initial_players.get('A',{}).get('control')=='play a'
                    and initial_players['A']['timer'][0]==0
                    and start_listening_button(lines,initial_players) is not None):
                # The gate authorizes first playback, never an assumed rating
                # schema. Confirm all actual fields after complete recording.
                listen_first={'id':'visible_start_gate_listen_first_v1',
                    'capture_order':['A','B'],'form_confirmation':'after_complete_recordings',
                    'output_schema_confirmed':False}
            if listen_first:
                from audio_lab.durable_io import write_json
                write_json(self.folder/'listening_workflow.json',{**listen_first,'identity':self.identity})
                self.status('无参考音对话题：先启动并完整录下 A/B，听完再核对实际评分表和理由。')
            else:
                self.status('先识别完整评分表和理由要求，再录音及逐项分析。')
                prepare(self,KEYS)
                if not isinstance(getattr(self,'prefetched_form',None),tuple):
                    self.status('评分区尚未完整显示：先完成 A/B 录音以解锁，解锁后核验完整题型再启动分析。')
                image,lines,initial_players=self.top()
            from audio_lab.runtime_health import require_cuda,require_cpu_audio
            if getattr(self,'cpu_audio_review',False) is True:
                if getattr(self,'agent_assisted_submit',False) is not True:
                    raise RuntimeError('CPU 听评当前仅支持逐题在线复核模式。')
                require_cpu_audio(ROOT)
            else:
                from v2_policy import enabled
                if not enabled():require_cuda(ROOT)  # v2 reports actual invocation errors, no preflight.
            self.mark_phase('dialogue_capture')
            resume=getattr(self,'resume_source',None)
            if (not resume and not getattr(self,'force_fresh_retest',False)
                    and not (getattr(self,'v2_enabled',False) and getattr(self,'capture_resume_source',None))):
                from conversation_resume import same_question_recording_sources
                sources=same_question_recording_sources(self.folder.parent,self.identity,exclude=self.folder)
                resume=next((p for p in sources if (p/'conversation_review.json').exists()
                             and all((p/(n+'_playback.json')).exists() for n in ('A','B'))),None)
                if resume:
                    self.resume_source=resume
                    self.status('发现本题已保存的录音和分析，核验后直接接续回填，不重新做第 1 题。')
            if resume:
                from conversation_resume import same_question_source
                resume=same_question_source(resume,self.identity)
                if resume is None:
                    self.resume_source=None
                    self.capture_resume_source=None
                    self.status('当前已是新题，隔离旧题恢复资料，自动重新完整采集 A/B。')
            if resume:
                from conversation_resume import restore
                self.complete_resume_page_playback((image,lines,initial_players))
                try:restore(resume,self.folder,self.identity,self.durations)
                except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
                    resume=None;self.resume_source=None;self.capture_resume_source=None
                    self.resume_rejected=True
                    self.status('网页播放已完成，但旧资料未通过核验，重新完整录制本题 A/B：'+str(exc))
                if resume:
                    self.completed_player_epochs={name:getattr(self.mouse,'interference_count',0) for name in ('A','B')}
                    from conversation_form_prefetch import restore_template
                    restore_template(self,resume)
                    self.status('同题完整录音与分析摘要已核验恢复；重新验证网页回填，完成后自动提交并接续下一题。'
                            if self.submit or getattr(self,'agent_assisted_submit',False) else '同题完整录音与分析摘要已核验恢复；重新验证网页复听与回填，保持不提交。')
            if not resume:
                if (not getattr(self,'capture_resume_source',None) and not getattr(self,'resume_rejected',False)
                        and not getattr(self,'force_fresh_retest',False)):
                    from conversation_resume import same_question_recording_sources
                    sources=same_question_recording_sources(self.folder.parent,self.identity,exclude=self.folder)
                    source=next((p for p in sources if all((p/(n+'_playback.json')).exists() for n in ('A','B'))),None)
                    if source is not None:
                        self.capture_resume_source=source
                        self.status('发现同题未提交录音，逐项核验后接续；本题尚未完成，不重新计为新题。')
                if getattr(self,'capture_resume_source',None):
                    self.complete_resume_page_playback((image,lines,initial_players))
                elif not getattr(self,'resume_rejected',False):
                    self.ensure_listening_started((image,lines,initial_players))
                for name in ('A','B'):
                    capture_resume=getattr(self,'capture_resume_source',None)
                    if capture_resume:
                        from conversation_resume import restore_recording
                        _,player=self.find(name);total=player['timer'][1]
                        if restore_recording(capture_resume,self.folder,self.identity,name,total):
                            self.durations[name]=total
                            if player['timer'][0]==total and player['control'].startswith('play '):
                                completed=getattr(self,'completed_player_epochs',{})
                                completed[name]=getattr(self.mouse,'interference_count',0)
                                self.completed_player_epochs=completed
                                if name=='A' and getattr(self,'v2_enabled',False):
                                    self.completed_a_scope={'identity':tuple(self.identity),'epoch':getattr(self.mouse,'interference_count',None),
                                        'revision':getattr(self,'player_action_revisions',{}).get('A',0)}
                            label='完整录音'
                            if getattr(self,'v2_enabled',False):
                                proof=json.loads((self.folder/(name+'_playback.json')).read_text(encoding='utf-8'))
                                if not proof.get('complete_playback_observed'):
                                    label='有效部分录音（覆盖 '+format(proof['coverage']['ratio'],'.1%')+'）'
                            self.status(name+' 同题'+label+'与原始采集哈希已核验，复用而不重播。')
                            continue
                    self.record(name)
            if not isinstance(getattr(self,'prefetched_form',None),tuple):self.form_prefetch_attempts=0
            return self.analyze_and_fill(resume=resume)
        except RationaleReviewReady:
            raise
        except Exception as exc:
            from conversation_rationale import RationaleBlocked
            if isinstance(exc,RationaleBlocked) and getattr(self,'continuous_recovery',False):
                from conversation_rationale import PreferenceReviewBlocked
                self.preference_review_pending=isinstance(exc,PreferenceReviewBlocked)
                from conversation_rationale import review_signature,new_bound_review
                if new_bound_review(self.folder,self.identity,getattr(self,'applied_rationale_review_signature',None)):
                    raise RationaleReviewReady('在线听评已在理由核验时到达，立即复用本题结果继续。')
                self.rationale_review_signature=review_signature(self.folder)
                self.rationale_review_pending=True
                if self.replay_driver is not None:
                    self.replay_driver.stop();self.replay_driver=None
                self.stop_capture()
                self.status(('本题偏好或理由未通过核验，等待复核：' if self.preference_review_pending else '本题评分／理由待复核：')+
                    str(exc)+'；录音及现有内容已保留，当前没有后台分析在运行。')
                return self.wait_for_manual_submit()
            self.status(('本题暂未完成，准备恢复：' if getattr(self,'continuous_recovery',False)
                         else '自动流程停止：')+str(exc))
            (self.folder/'failure.json').write_text(json.dumps({'error':str(exc),'type':type(exc).__name__},ensure_ascii=False,indent=2),encoding='utf-8')
            raise
        finally:
            if self.replay_driver is not None:
                try:self.replay_driver.stop()
                except Exception as exc:self.status('复听停止后的暂停状态未确认：'+str(exc))
            try:
                self.stop_capture()
            finally:
                try:self.save_capture_recovery_plan()
                except Exception as exc:
                    # Evidence diagnostics must not replace the original failure.
                    self.send('status','补录规划未保存，原始录音保留：'+str(exc))

    def prepare_online_review_wait(self,answers,required_keys=None):
        missing=set(required_keys or ('overall',)).intersection(('overall','naturalness','responsiveness'))-set(answers)
        if (getattr(self,'direct_audio_review',False) or getattr(self,'agent_assisted_submit',False)) and missing:
            from conversation_rationale import review_signature,new_bound_review
            self.rationale_review_signature=review_signature(self.folder)
            self.rationale_review_missing_keys=missing
            if new_bound_review(self.folder,getattr(self,'identity',()),None,required_any=missing):
                raise RationaleReviewReady('在线听评已在等待前到达，立即复用录音继续填写。')
            self.rationale_review_pending=True
            return True
        return False

    def wait_for_manual_submit(self,after_automatic_submit=False):
        """Wait for a stable new ID; only auto-submit mode navigates upward."""
        from worker_watch import pulse
        if not after_automatic_submit:
            self.mark_phase('await_preference_review' if getattr(self,'preference_review_pending',False) else
                            'await_rationale_review' if getattr(self,'rationale_review_pending',False) else
                            'await_agent_submit' if getattr(self,'agent_assisted_submit',False) else 'await_manual_submit')
        if after_automatic_submit:
            # The footer survives submission; the new ID is above the fold.
            # Navigation is safe here, but an old Submit must never be retried.
            image=self.grab(self.hwnd)[0]
            self.scroll_page(image,down=False,notches=24)
        candidate=None
        count=0
        reset_count=0
        agent_header_revealed=False
        while not self.event.wait(.8):
            pulse('conversation_waiting_for_user_submit')
            if not after_automatic_submit and getattr(self,'agent_assisted_submit',False):
                from agent_submit import perform
                if perform(self):return self.wait_for_manual_submit(after_automatic_submit=True)
            if getattr(self,'rationale_review_pending',False):
                from conversation_rationale import new_bound_review
                if new_bound_review(self.folder,self.identity,self.rationale_review_signature,
                                    required_any=getattr(self,'rationale_review_missing_keys',None)):
                    raise RationaleReviewReady('本题在线听评已补全，复用录音并继续填写。')
            try:
                image=self.grab(self.hwnd)[0]
                if ((getattr(self,'direct_audio_review',False) or getattr(self,'agent_assisted_submit',False)) and getattr(self,'agent_submission_observed',False)
                        and not agent_header_revealed):
                    self.mark_phase('next_question_verifying')
                    self.status('本题已提交，正在接续下一题。')
                    self.scroll_page(image,down=False,notches=24)
                    agent_header_revealed=True
                    continue
                reader=getattr(self.detector,'read_question_marker',None)
                verified=reader(image,fresh=True) if callable(reader) else ()
                if isinstance(verified,(tuple,list)) and {'prompt','run'}<=dict(verified).keys():
                    marker=verified
                    native_lines=getattr(self.detector,'last_marker_lines',None)
                    lines=native_lines if isinstance(native_lines,(tuple,list)) else []
                else:
                    lines,_=self.detector.ocr(image,use_cls=False)
                    marker=question_marker(lines or [])
                # Small full-page OCR often drops the new Prompt label. Use
                # the dedicated header reader rather than waiting indefinitely
                # on a question that the user has already submitted.
                try:fields=dict(marker or ())
                except (TypeError,ValueError):fields={}
                if not {'prompt','run'}<=fields.keys() or len(fields.get('prompt',''))<5:
                    reader=getattr(self.detector,'read_question_marker',None)
                    if callable(reader):
                        verified=reader(image,fresh=True)
                        if isinstance(verified,(tuple,list)) and {'prompt','run'}<=dict(verified).keys():
                            marker=verified
                if (getattr(self,'direct_audio_review',False) and getattr(self,'delivery_only_form',False)
                        and not {'prompt','run'}<=dict(marker or ()).keys()):
                    from conversation_task_profile import new_unheard_delivery_page
                    reset_count=reset_count+1 if new_unheard_delivery_page(lines or []) else 0
                    if reset_count>=2:
                        self.scroll_page(image,down=False,notches=24)
                        reset_count=0
                        continue
            except Exception:
                candidate=None;count=0
                continue
            if not marker or marker_matches(self.identity,marker):
                candidate=None;count=0
                continue
            if candidate is not None and marker_matches(candidate,marker):
                count+=1
            else:
                candidate=marker;count=1
            if count>=2:
                self.mark_phase('next_question_confirmed')
                self.next_identity=marker
                self.bind_identity_pixels(image,lines or [])
                self.next_identity_patch=getattr(self,'identity_patch',None)
                if after_automatic_submit:
                    path=self.folder/'submit_attempt.json'
                    if path.exists():
                        from audio_lab.durable_io import write_json
                        attempt=json.loads(path.read_text(encoding='utf-8'))
                        attempt.update(outcome='confirmed_new_question',next_question=marker)
                        write_json(path,attempt)
                self.status('已检测到网页进入新题，结束上一题等待，继续听评。')
                return True
        return False


def start_conversation(app):
    hwnd=app.select_window()
    app.start_task(conversation_work(app,hwnd))


def conversation_work(app,hwnd):
    def work(event,send):
        work.startup_complete=False
        send('conversation_startup',{'state':'checking','sequence':getattr(app,'conversation_sequence_start',1)})
        # Resolve the installed audio backend before page OCR or activation.
        # CPU recovery keeps the agent-reviewed submission contract.
        cpu_audio=getattr(app,'conversation_cpu_audio_review',False) is True
        from v2_policy import enabled
        if not enabled() and (cpu_audio or getattr(app,'conversation_direct_audio_review',False) is True or
                getattr(app,'conversation_agent_assisted_submit',False) is True):
            from conversation_startup import prepare_runtime
            send('status','先检查音频模型运行环境，再识别页面…')
            runtime=prepare_runtime(Path(__file__).resolve().parent,cpu_requested=cpu_audio,
                agent_assisted=getattr(app,'conversation_agent_assisted_submit',False) is True,
                automatic_votes=getattr(app,'conversation_auto_submit',False) is True,
                gpu_required=getattr(app,'conversation_gpu_only',False) is True)
            cpu_audio=runtime['device']=='cpu'
            send('conversation_startup',{'state':'ready',**runtime})
            send('status',runtime['notice'])
        if not cpu_audio and not enabled():
            from audio_lab.local_service import ensure_service
            send('status','正在核对本机听评服务…')
            ensure_service(Path(__file__).resolve().parent,event,
                           on_status=lambda text:send('status',text))
        if event.is_set():return
        work.startup_complete=True
        app.activate(hwnd)
        if app.detector is None:
            from vision import Detector
            app.detector=Detector()
        next_identity=()
        next_patch=None
        transition_retries=0
        completed=0
        sequence_start=getattr(app,'conversation_sequence_start',1)
        recovery_count=0
        repeated_errors={}
        pending_submission=None
        question_limit=getattr(app,'question_limit',None)
        continuous=getattr(app,'conversation_continuous',False) is True
        while not event.is_set():
            auto=getattr(app,'conversation_auto_submit',False) is True
            if pending_submission is None:
                from v2_policy import enabled
                if enabled():
                    from conversation_v2 import ConversationV2
                    flow_class=ConversationV2
                else:flow_class=ConversationAuto
                flow=flow_class(hwnd,app.detector,event,send,
                                  submit=auto and not getattr(app,'conversation_test_before_submit',False),
                                  recovery_backend=getattr(app,'conversation_recovery_backend',None),
                                  allow_candidate_auto_submit=auto,
                                  background_listening=getattr(app,'conversation_background_listening',False))
                app.conversation_workflow=flow
                flow.direct_audio_review=getattr(app,'conversation_direct_audio_review',False)
                flow.cpu_audio_review=cpu_audio
                flow.gpu_required=getattr(app,'conversation_gpu_only',False) is True
                flow.agent_assisted_submit=getattr(app,'conversation_agent_assisted_submit',False)
                # The reference mode uses actual role/order model consensus,
                # unlike ordinary CPU notes which still need online review.
                flow.reference_consensus_auto_submit=bool(
                    getattr(app,'conversation_agent_assisted_submit',False) is True
                    and not getattr(app,'conversation_test_before_submit',False))
                flow.continuous_recovery=continuous
                flow.mouse.reacquire_focus=lambda:app.activate(hwnd)
                flow.mouse.reacquire_idle_seconds=1.2
                flow.resume_source=getattr(app,'conversation_resume_folder',None)
                flow.capture_resume_source=getattr(app,'conversation_capture_resume_folder',None)
                # Recovery hints are scoped to this single new worker.
                app.conversation_resume_folder=None
                app.conversation_capture_resume_folder=None
                flow.expected_start_identity=next_identity
                flow.expected_start_patch=next_patch
                send('conversation_reset',sequence_start+completed)
            else:flow=pending_submission
            try:
                advanced=(flow.run() if pending_submission is None else
                          flow.wait_for_manual_submit(after_automatic_submit=True))
            except RationaleReviewReady:
                if event.is_set():break
                app.conversation_resume_folder=flow.folder
                next_identity=tuple(flow.identity)
                patch=getattr(flow,'identity_patch',None)
                next_patch=patch.copy() if isinstance(patch,np.ndarray) else None
                pending_submission=None
                send('status','本题听评已补全，继续填写理由；不重录、不重做模型分析。')
                continue
            except QuestionChanged:
                if event.is_set():break
                transition_retries+=1
                if transition_retries>3:
                    raise RuntimeError('题号连续无法稳定核验，已保留资料并暂停本轮；恢复清晰题号后可继续，不再无限重读。')
                send('status','当前题号需要重新核对，隔离旧题资料并自动接续本轮，无需重新开始。')
                continue
            except RuntimeError as exc:
                if not continuous or event.is_set():raise
                recovery_count+=1
                folder=Path(flow.folder)
                from audio_lab.runtime_health import RuntimeUnavailable
                environment_error=isinstance(exc,RuntimeUnavailable) or any(s in str(exc) for s in (
                    'WinError 4551','CUDA audio runtime unavailable','应用程序控制策略已阻止'))
                layout_limit=isinstance(exc,PlayerRecognitionLimit)
                from conversation_rationale import RationaleBlocked
                rationale_blocked=isinstance(exc,RationaleBlocked)
                page_unavailable=isinstance(exc,TaskPageUnavailable)
                from v2_policy import enabled
                v2_input_context=enabled() and 'v2 输入权限等待超时' in str(exc)
                v2_nonrecoverable=enabled() and any(s in str(exc) for s in ('v2 无有效音频','不重复已失败点击','v2 已记录 5 次','不足 60%','v2 输入权限等待超时'))
                permanent=environment_error or layout_limit or rationale_blocked or page_unavailable or v2_nonrecoverable
                signature=re.sub(r'\b\d+\b','<n>',str(exc))
                repeated_errors[signature]=repeated_errors.get(signature,0)+1
                from audio_lab.durable_io import write_json
                write_json(folder/'continuous_recovery.json',{'error':str(exc),
                    'same_error_attempts':repeated_errors[signature],'question_failures':recovery_count,
                    'permanent_environment_error':environment_error,'layout_recognition_limit':layout_limit,'retry_limit':3})
                if permanent or repeated_errors[signature]>=3 or recovery_count>=5:
                    has_audio=any(folder.rglob('*.wav'))
                    has_analysis=any((folder/n).exists() for n in ('conversation_review.json','reference_result.json'))
                    retained=('已保留本题录音和分析；' if has_audio and has_analysis else
                              '已保留本题录音；分析尚未完成；' if has_audio else
                              '已保存本题识别现场；尚未生成录音和分析；')
                    if layout_limit and not has_analysis:
                        saved=[name for name in ('Reference1','Reference2','A','B') if (folder/(name+'.wav')).exists()]
                        missing=[name for name in ('A','B') if not (folder/(name+'.wav')).exists()]
                        if missing:
                            retained='已保存 '+('、'.join(saved) or '现场')+'；尚缺完整 '+ '、'.join(missing)+' 录音，未进入评分分析；'
                    raise RuntimeError(retained+('输入权限等待超时，等待恢复焦点或鼠标空闲，' if v2_input_context else '当前窗口未显示任务页，' if page_unavailable else '本题布局补识别已达到上限，' if layout_limit else '运行环境故障不能靠重试恢复，' if environment_error else '本题评论需要修复或核对，' if rationale_blocked else '本题重复失败达到上限，')+
                        '暂停自动尝试，避免继续空跑：'+str(exc)) from exc
                if (folder/'submit_attempt.json').exists():
                    pending_submission=flow
                    message='已尝试提交，等待核验换题；不会重填或重复提交。'
                else:
                    if enabled():
                        from v2_recovery_source import retain
                        retain(app,flow)
                    elif (folder/'conversation_review.json').exists() and all(
                            (folder/(name+'.wav')).exists() for name in ('A','B')):
                        app.conversation_resume_folder=folder
                    else:app.conversation_capture_resume_folder=folder
                    message='本题资料已保留，自动接续剩余步骤。'
                send('status','连续运行 · '+message+' '+str(exc))
                if event.wait(min(15,2*recovery_count)):break
                continue
            if advanced is not True:
                break
            pending_submission=None
            recovery_count=0
            repeated_errors={}
            completed+=1
            if type(question_limit) is int and completed>=question_limit:
                break
            next_identity=getattr(flow,'next_identity',())
            next_patch=getattr(flow,'next_identity_patch',None)
            transition_retries=0
            app.conversation_resume_folder=None
            app.conversation_capture_resume_folder=None
    work.task_kind='conversation'
    work.startup_complete=False
    return work
