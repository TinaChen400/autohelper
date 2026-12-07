"""Opt-in v2: keep baseline production code and other task types separate."""
import hashlib,json,shutil,subprocess,time,wave
from pathlib import Path
import cv2,numpy as np
from conversation_auto import ConversationAuto,PlaybackOriginMissed,confirmed_from_press,confirmed_playback_start,start_listening_button
from v2_policy import coverage,COVERAGE_THRESHOLD,STALL_SECONDS,START_ATTEMPTS,START_BUDGET
from v2_handbook import record,exception

class ConversationV2(ConversationAuto):
    v2_enabled=True
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from v2_single_comparison import install
        install()
        from v2_badge_reader import attach
        self.v2_original_badge_reader=attach(self.detector)
        from v2_form_reader import attach as attach_form
        self.v2_original_rating_reader=attach_form(self.detector)
        self.fast_reference_start=False
        self.mouse.context_wait_seconds=10
        self.mouse.release_keys_immediately=True
        self.mouse.atomic_key_input=True
        from v2_typing import bind as bind_typing
        bind_typing(self.mouse)
        from v2_retest_ownership import install as install_retest_ownership
        install_retest_ownership(self)
        from v2_capture import Capture
        self.v2_capture=Capture(self.hwnd);self.grab=self.v2_capture
        self.log('capture_surface_bound',backend='WindowsGraphicsCapture',input_hwnd=self.hwnd,capture_hwnd=self.v2_capture.capture_hwnd,geometry=self.v2_capture.geometry)
        from v2_rationale_placeholder import install as install_placeholder
        self.v2_restore_placeholder=install_placeholder(self.detector)

    def top(self):
        from v2_result_form import header_view as result_header_view
        quick=result_header_view(self)
        if quick is not None:return quick
        saved=getattr(self,'_v2_start_view',None)
        if saved is not None:
            self._v2_start_view=None
            return saved
        if not self.identity:return super().top()
        from v2_page_scan import restore_top
        from v2_layout import read_view
        from rating_reader import question_marker
        view=read_view(self)
        if not (dict(question_marker(view[1]))==dict(self.identity) and 'A' in view[2]):
            view=restore_top(self,view[0],self.identity,24)
        self.v2_form_scroll_scope={'identity':dict(self.identity),'notches':0}
        return view

    def scroll_page(self,image,down=True,notches=3):
        from v2_canvas import bounds
        left,top,width,height=bounds(image)
        requested_notches=notches
        if down and notches<=3:notches=1
        self.mouse.scroll(image.shape,down=down,notches=notches,quick=True,
                          point=(left+width*.97,top+height*.5))
        # A sent wheel event does not mean the remote rendered frame moved.
        from v2_page_scan import body_same
        began=time.monotonic();moved=False;stable=0;previous=image;last_change=began
        budget=4 if getattr(self,'v2_bottom_probe',False) else 7
        while time.monotonic()-began<budget:
            self.mouse.wait_observation(.2)
            fresh=self.grab(self.hwnd)[0]
            moved=moved or not body_same(image,fresh)
            if body_same(previous,fresh):stable+=1
            else:stable=0;last_change=time.monotonic()
            previous=fresh
            if moved and stable>=3 and time.monotonic()-last_change>=1.2:break
        self.log('scroll_render_observed',down=down,requested_notches=requested_notches,notches=notches,moved=moved,settled=stable>=2,seconds=time.monotonic()-began)
        scope=getattr(self,'v2_form_scroll_scope',None)
        if isinstance(scope,dict):
            if down and moved and stable>=2 and scope['identity']==dict(self.identity):scope['notches']+=notches
            else:self.v2_form_scroll_scope=None
        if stable<2:self.log('scroll_codec_noise_retained',clicks_still_require_fresh_control_validation=True)
    def log(self,event,**fields):
        return record(event,folder=self.folder,identity=self.identity,**fields)

    def status(self,text):
        self.v2_last_status=text
        if '总体偏好尚无可靠结论' in text:
            try:pending=json.loads((self.folder/'overall_delivery_review.json').read_text(encoding='utf-8'))
            except (OSError,ValueError):pending={}
            if pending.get('state')=='rationale_pending' and pending.get('choice') in ('A','B','Both Good','Both Bad'):
                choice=pending['choice']
                text=f'本题选择 {choice} 的依据已保留，理由措辞仍待调整；未填写或提交，不重新比较。'
                self.send('conversation_result',{'required_keys':['overall'],
                    'judgments':{'overall':{'judgment':choice,'uncertainty':'wording_pending'}},
                    'rationale_preview':f'选择 {choice} 已保留，理由待调整。'})
        if getattr(self,'resume_source',None) or getattr(self,'capture_resume_source',None):
            text='恢复当前题（计时为本次恢复）：'+text
        super().status(text)
        if any(s in text for s in ('失败','停止','暂停','未响应','遮挡','失去焦点','恢复')):
            self.log('status_interruption',detail=text)

    def wait_for_manual_submit(self,*args,**kwargs):
        if getattr(self,'rationale_review_pending',False):
            from conversation_rationale import RationaleBlocked
            detail=getattr(self,'v2_last_status','理由未通过核验，保留已有内容')
            self.log('rationale_wait_replaced_by_explicit_stop',detail=detail,model_restarted=False)
            raise RationaleBlocked('V2 理由输入受阻，已停止并保留本题结果；不静默等待、不重录：'+detail)
        return super().wait_for_manual_submit(*args,**kwargs)

    def run(self):
        self.v2_stage='identify'
        self.log('attempt_started',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 rationale_wait_guard_registered=type(self).wait_for_manual_submit is not ConversationAuto.wait_for_manual_submit)
        try:
            from v2_policy import recognize
            self.status('v2 结构快识别：核对当前题号、关键说明和真实起播控件；完整表单在听录后确认。')
            from v2_fast_start import try_start_view
            view=try_start_view(self) if not (getattr(self,'resume_source',None) or getattr(self,'capture_resume_source',None)) else None
            from v2_page_scan import scan
            if view is None:view=scan(self)
            score=self.v2_scan_report['recognition']
            self.log('task_type_recognized',**score)
            if not score['accepted']:
                raise RuntimeError('v2 当前页面未匹配整体偏好理由题或存在独立维度冲突；保留现场，不套用本分支。')
            self._v2_start_view=view
            result=super().run()
            self.log('attempt_finished',advanced=result)
            return result
        except BaseException as exc:
            if '远程停止操作无法及时获得焦点或鼠标权限' in str(exc):
                exc.args=('v2 输入权限等待超时：目标远程窗口未取得焦点或鼠标尚未空闲，已暂停；'
                          '请保持所选窗口在前台并松开鼠标后再继续。不是网页停计时操作，未继续点击。',)
            exception('attempt_stopped',exc,folder=self.folder,identity=self.identity,
                      stage=getattr(self,'v2_stage','unknown'))
            try:cv2.imwrite(str(self.folder/'v2_stop.png'),self.grab(self.hwnd)[0])
            except Exception:pass
            raise
        finally:
            restore=getattr(self,'v2_restore_placeholder',None)
            if restore is not None:restore()
            from v2_single_comparison import uninstall
            uninstall()
            proc=getattr(self,'v2_prestarted_process',None)
            if proc is not None and proc.poll() is None:
                from model_process import stop_owned_tree
                stop_owned_tree(proc)
            capture=getattr(self,'v2_capture',None)
            if capture is not None:capture.close()
            original=getattr(self,'v2_original_badge_reader',None)
            if original is not None:
                self.detector.read_question_marker=original
                if hasattr(self.detector,'_v2_badge_reader_original'):del self.detector._v2_badge_reader_original
            original_rating=getattr(self,'v2_original_rating_reader',None)
            if original_rating is not None:
                self.detector.rating_lines=original_rating
                if hasattr(self.detector,'_v2_rating_lines_original'):del self.detector._v2_rating_lines_original

    def mark_phase(self,phase):
        self.v2_stage=phase;super().mark_phase(phase);self.log('phase_started',stage=phase)

    def ensure_listening_started(self,initial=None,_gate_retry=0):
        view=self.observe() if initial is None else initial
        # Larger readable text may put A's button behind the sticky footer.
        # Move the real page a little; never treat a clipped button as absent.
        if 'A' not in view[2] and any(s>=.6 and ''.join(c for c in t.lower() if c.isalpha())=='startlistening' for _,t,s in view[1]):
            from v2_layout import read_view
            from rating_reader import question_marker
            totals={v['anchors']['player_A']['timer'][1] for v in self.v2_scan_report['views'] if 'player_A' in v.get('anchors',{})}
            if len(totals)!=1:raise RuntimeError('v2 整页证据缺少唯一A时长，未猜测启动。')
            scope={'identity':dict(self.identity),'epoch':getattr(self.mouse,'interference_count',0),
                   'total':next(iter(totals)),'started':time.monotonic()}
            for attempt in range(3):
                self.scroll_page(view[0],down=True,notches=2)
                view=read_view(self)
                marker=self.detector.read_question_marker(view[0],fresh=True)
                if ((set(dict(marker))=={'prompt','run'} and dict(marker)!=dict(self.identity))
                        or scope['epoch']!=getattr(self.mouse,'interference_count',0)):
                    raise RuntimeError('v2 启动控件移出页脚后本题号未核验，未点击。')
                if dict(marker)==dict(self.identity):self.bind_identity_pixels(view[0],getattr(self.detector,'last_marker_lines',()) or view[1])
                self.log('start_player_exposed',attempt=attempt+1,player_visible='A' in view[2])
                if 'A' in view[2]:
                    if view[2]['A']['timer']!=(0,scope['total']) or view[2]['A']['control']!='play a':
                        raise RuntimeError('v2 露出A后的真实零点或时长不符，未点击。')
                    self.v2_owned_start_scope=scope
                    break
        if getattr(self,'_v2_gate_capture_active',False):
            return super().ensure_listening_started(view,_gate_retry=_gate_retry)
        initial_a=view[2].get('A',{})
        gate=start_listening_button(view[1],view[2],minimum_confidence=.6) if initial_a.get('timer',(1,1))[0]==0 and initial_a.get('control')=='play a' else None
        if gate is None:return super().ensure_listening_started(view,_gate_retry=_gate_retry)
        # First-listen unlocking is real playback, not disposable warm-up.
        # Open the recorder BEFORE the one Start listening click.
        self._v2_gate_capture_active=True
        try:
            self.start_capture('A')
            began=time.monotonic()
            origin={'current':0,'total':view[2]['A']['timer'][1],'monotonic':began,
                    'evidence_kind':'verified_zero_before_start_gate'}
            from v2_gate_guard import validate
            class StartGateNotPressed(RuntimeError):pass
            def before_press():
                fresh=self.grab(self.hwnd)[0]
                if not validate(self,fresh,gate,view[2]['A'],getattr(self,'v2_owned_start_scope',None)):
                    raise StartGateNotPressed('v2 首听点击前真实控件或题目范围未通过，未点击。')
                self.v2_gate_press_time=time.monotonic()
            for attempt in range(5):
                try:
                    self.mouse.click_box(gate,view[0].shape,before_press=before_press,quick=True)
                    break
                except StartGateNotPressed:
                    self.log('start_gate_relocated_before_input',attempt=attempt+1,actual_click_sent=False)
                    if attempt==4:raise
                    self.mouse.wait_observation(.5)
                    from v2_layout import read_view
                    view=read_view(self)
                    if 'A' not in view[2]:raise
                    gate=start_listening_button(view[1],view[2],minimum_confidence=.6)
                    if gate is None:raise
            self.log('start_listening_pressed',identity_scope='owned_scroll_from_verified_header' if getattr(self,'v2_owned_start_scope',None) else 'visible_badge')
            self.mouse.wait_observation(.5)
            while True:
                _,a=self.find_visible_player('A',verify_identity=False)
                elapsed=time.monotonic()-self.v2_gate_press_time
                self.log('start_gate_response_observed',elapsed=elapsed,control=a['control'],timer=a['timer'])
                if a['control']=='pause' and 0<=a['timer'][0]<=elapsed+2.25:break
                if elapsed>=10:raise RuntimeError('v2 Start点击10秒后未确认真实播放，不重复点击。')
                self.mouse.wait_observation(.2)
            origin['monotonic']=self.v2_gate_press_time
            self.durations['A']=a['timer'][1]
            rows=[origin,*self.wait_end(a,recording=True,origin_confirmed=True,origin_reading=origin)]
            self.finish_capture('A',a['timer'][1],rows)
            self.v2_first_captures={'A'}
            # Open B capture before localizing its automatic playback. Never
            # click an already running B or bypass its first-listen lock.
            self.start_capture('B')
            from v2_autoplay import wait_for_b
            b,origin=wait_for_b(self)
            self.durations['B']=b['timer'][1]
            rows=[origin,*self.wait_end(b,recording=True,origin_confirmed=True,origin_reading=origin)]
            self.finish_capture('B',b['timer'][1],rows)
            self.v2_first_captures.add('B')
        finally:self._v2_gate_capture_active=False

    def complete_resume_page_playback(self,initial=None):
        from rating_reader import question_marker
        import re
        source=getattr(self,'resume_source',None) or getattr(self,'capture_resume_source',None)
        if source:
            from v2_recovery_source import select,records
            resolved=select(self,search=True)
            if resolved is None:
                self.log('invalid_recovery_hint_discarded',source=str(source),normal_capture_required=True)
                self.resume_source=None;self.capture_resume_source=None
                return self.ensure_listening_started(initial)
            if Path(source).resolve()!=resolved.resolve():
                self.log('recovery_hint_replaced_by_bound_recording',rejected=str(source),source=str(resolved))
            source=resolved;self.capture_resume_source=resolved
        if (initial is not None and source and len(records(source,self.identity))==2
                and dict(question_marker(initial[1]))==dict(self.identity)):
            readings=[];confirmed=0
            for _ in range(5):
                self.mouse.check();image=self.grab(self.hwnd)[0];h,w=image.shape[:2]
                from v2_canvas import bounds
                left,top,width,height=bounds(image)
                lines=self.detector.ui_lines(image[int(top+height*.84):int(top+height*.97),left:int(left+width*.55)],max_aspect=60)
                text=' '.join(t for _,t,s in lines if s>=.75);readings.append(text)
                compact=re.sub('[^a-z0-9]','',text.lower())
                if 'a100b100' in compact and 'notheard' not in compact:confirmed+=1
                if confirmed>=2:
                    totals={}
                    for name in 'AB':
                        proof=records(source,self.identity).get(name)
                        if proof is None:raise RuntimeError('v2 本题恢复记录在核验时改变，保留现场，未猜测播放时长。')
                        from v2_legacy_capture import playback_identity
                        if playback_identity(source,proof)!=dict(self.identity):raise RuntimeError('v2 恢复音频的本题号不一致')
                        totals[name]=proof['expected_seconds']
                    self.durations.update(totals)
                    (self.folder/'resume_page_playback.json').write_text(json.dumps({'identity':self.identity,
                        'totals':totals,'totals_source':'same_question_saved_clock_evidence','page_playback_complete':True,
                        'current_footer_readings':readings,'basis':'two_fresh_literal_A100_B100_percentages_in_bound_heard_progress_footer',
                        'new_playback_performed':False,'archive_validation_still_required':True},ensure_ascii=False,indent=2),encoding='utf-8')
                    self.log('page_unlock_status_reused',readings=readings,new_playback_performed=False)
                    return
                self.mouse.wait_observation(.2)
            self.log('page_unlock_status_inconclusive',readings=readings,confirmed=confirmed)
        return super().complete_resume_page_playback(initial)

    def find(self,name):
        if name not in ('A','B'):return super().find(name)
        return self.find_visible_player(name,verify_identity=True)

    def read_player(self,anchor,_retry=0,_pixel_retry=0):
        if anchor['name'] not in ('A','B'):return super().read_player(anchor,_retry=_retry,_pixel_retry=_pixel_retry)
        from conversation_auto import player_rows
        from player_control_crop import read
        from player_pixel_cache import remember
        for attempt in range(3):
            self.mouse.check_context(require_focus=False)
            image=self.grab(self.hwnd)[0]
            from v2_player_reader import read as read_bound
            direct=read_bound(self.detector,image,anchor) if callable(getattr(self.detector,'ocr',None)) else None
            if direct is not None:
                remember(self,image,direct,state_verified=True)
                self.publish_player_observation(direct)
                return image,direct
            lines=read(self.detector,image,anchor) or []
            player=player_rows(lines,image).get(anchor['name'])
            if player is None:
                lines=self.detector.ui_lines(image,max_aspect=24)
                player=player_rows(lines,image).get(anchor['name'])
            if player is not None:
                same_total=player['timer'][1]==anchor['timer'][1]
                def center(box):return np.array([box[0]+box[2]/2,box[1]+box[3]/2])
                same_position=max(abs(center(player['header'])-center(anchor['header'])))<=12 and max(abs(center(player['button'])-center(anchor['button'])))<=22
                if same_total and same_position:
                    remember(self,image,player,state_verified=True)
                    self.publish_player_observation(player)
                    return image,player
                self.log('local_player_layout_mismatch',player=anchor['name'],expected=anchor,observed=player,same_total=same_total,same_position=bool(same_position))
                raise RuntimeError('播放器定位变化或计时不可读，停止录音。')
            if attempt==0:self.park_player_pointer(image,anchor)
            self.mouse.wait_observation(.2)
        cv2.imwrite(str(self.folder/('v2_'+anchor['name']+'_local_read_failed.png')),image)
        self.log('local_player_read_failed',player=anchor['name'],lines=[{'text':t,'score':float(s)} for _,t,s in lines])
        raise RuntimeError('播放器定位变化或计时不可读，停止录音。')

    def confirm_v2_identity_conflict(self,observed,verified):
        """Resolve one noisy badge only with two new complete, exact readings."""
        expected=dict(self.identity or ());readings=[]
        if set(expected)!={'prompt','run'}:return False
        for _ in range(5):
            self.mouse.check();self.mouse.wait_observation(.2)
            frame=self.grab(self.hwnd)[0]
            marker=self.detector.read_question_marker(frame,fresh=True)
            fields=dict(marker or ());readings.append(fields)
            counts={tuple(sorted(r.items())):sum(x==r for x in readings) for r in readings if set(r)==set(expected)}
            exact=sum(r==expected for r in readings)
            other=max((v for k,v in counts.items() if dict(k)!=expected),default=0)
            accepted=(exact>=2 and other<2) or (len(readings)==5 and exact>=3 and exact>other)
            if fields==expected and accepted:
                self.bind_identity_pixels(frame,getattr(self.detector,'last_marker_lines',()) or ())
                self.log('identity_conflict_resolved',observed=dict(observed or ()),verified=dict(verified or ()),fresh_readings=readings,basis='two_exact_fresh_complete_badges')
                return True
        self.log('identity_conflict_unresolved',observed=dict(observed or ()),verified=dict(verified or ()),fresh_readings=readings)
        return False

    def record(self,name):
        if name in getattr(self,'v2_first_captures',set()):
            self.log('first_listen_capture_reused',player=name)
            return
        return super().record(name)

    def pause_other_player(self,name):
        scope=getattr(self,'completed_a_scope',None);epoch=getattr(self.mouse,'interference_count',None)
        if (name=='B' and isinstance(scope,dict) and type(epoch) is int
                and scope.get('identity')==tuple(self.identity) and scope.get('epoch')==epoch
                and scope.get('revision')==getattr(self,'player_action_revisions',{}).get('A',0)
                and getattr(self,'completed_player_epochs',{}).get('A')==epoch):
            self.log('completed_sibling_idle_reused',player='A',basis='same_question_idle_capture_scope_no_intervening_input')
            return
        return super().pause_other_player(name)

    def start_capture(self,name,revision=0):
        root=Path(__file__).resolve().parent
        self.current_capture_folder=self.folder/('capture_'+name+('_'+str(revision) if revision else ''))
        self.current_capture_folder.mkdir(parents=True,exist_ok=False)
        self.last_player=getattr(self,'last_player',None)
        log=(self.current_capture_folder/'capture.log').open('w',encoding='utf-8')
        try:self.capture=subprocess.Popen([str(root/'.venv/Scripts/python.exe'),str(root/'v2_recorder.py'),
            '--folder',str(self.current_capture_folder)],cwd=root,stdout=log,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        finally:log.close()
        deadline=time.monotonic()+6
        while time.monotonic()<deadline:
            if self.capture.poll() is not None:raise RuntimeError('v2 WASAPI 录音进程启动失败，保留 capture.log。')
            try:
                info=json.loads((self.current_capture_folder/'capture_status.json').read_text(encoding='utf-8'))
                if info.get('state')=='recording':
                    self.log('capture_backend_started',player=name,backend=info['backend'],device=info['device']);return
            except (OSError,ValueError):pass
            self.mouse.wait(.1)
        raise RuntimeError('v2 等待 WASAPI 录音启动超时。')

    def wait_end(self,player,recording=False,origin_confirmed=False,origin_reading=None):
        total=player['timer'][1];changed=time.monotonic();previous=None;rows=[]
        relocations=0
        baseline=origin_reading or {'current':player['timer'][0],'monotonic':time.monotonic()}
        while not self.event.is_set():
            for retry in range(12):
                try:_,current=self.read_player(player)
                except RuntimeError as exc:
                    if str(exc)!='播放器定位变化或计时不可读，停止录音。' or relocations>=2:raise
                    self.log('capture_player_relocated',player=player['name'],attempt=relocations+1,error=str(exc))
                    _,current=self.find(player['name']);player=current;relocations+=1
                now=time.monotonic()
                elapsed,duration=current['timer']
                backwards=previous is not None and elapsed<previous
                fast=elapsed-baseline['current']>now-baseline['monotonic']+2.25
                if not backwards and not fast:break
                self.log('timer_outlier_rechecked',player=player['name'],observed=elapsed,previous=previous,retry=retry+1,reason='backwards' if backwards else 'faster_than_elapsed_wall_time')
                if retry==11:raise RuntimeError('v2 连续新帧计时仍倒退或跳进，保留录音。')
                self.mouse.wait_observation(.2)
            if duration!=total:raise RuntimeError('v2 播放时长改变，保留本题录音。')
            row={'current':elapsed,'total':total,'control':current['control'],'monotonic':now}
            rows.append(row)
            if previous is None or elapsed!=previous:changed=now
            if recording:
                coverage([baseline,*rows],total)
                path=self.current_capture_folder/'capture_status.json'
                try:info=json.loads(path.read_text(encoding='utf-8'))
                except (OSError,ValueError):info={}
                if now-baseline['monotonic']>=10 and info.get('seconds',0)>=8 and info.get('pcm_peak',0)==0:
                    self.log('capture_no_signal',player=player['name'],seconds=info.get('seconds'),device=info.get('device'))
                    if getattr(self,'v2_probe_on_silence',False):
                        root=Path(__file__).resolve().parent
                        report=self.folder/'output_device_probe.json'
                        with report.open('w',encoding='utf-8') as out:
                            completed=subprocess.run([str(root/'audio_lab/.venv/Scripts/python.exe'),'-X','utf8',
                                '-m','audio_lab.probe_outputs','--seconds','1'],cwd=root,stdout=out,stderr=subprocess.STDOUT,timeout=10,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                        self.log('output_probe_while_playing',player=player['name'],page_position=elapsed,
                                 path=str(report),returncode=completed.returncode)
                    raise RuntimeError('v2 无有效音频：播放已启动但录音持续全静音，停止整段空录；检查远程音频或输出设备。')
            if elapsed==total:return rows
            stopped=current['control']!='pause' and elapsed<total
            stalled=now-changed>=STALL_SECONDS
            if stopped or stalled:
                evidence=coverage([baseline,*rows],total)
                self.log('playback_interrupted',player=player['name'],reason='stalled' if stalled else 'paused',coverage=evidence)
                if recording and evidence['ratio']>=COVERAGE_THRESHOLD:return rows
                raise RuntimeError('v2 播放 10 秒无进展或中途暂停，可用覆盖不足 60%；保留录音，不整题盲目重跑。')
            previous=elapsed
            self.send('conversation_progress',{'phase':'录音 v2','player':player['name'],'current':elapsed,'total':total})
            self.mouse.wait_observation(.35)
        raise RuntimeError('v2 人工停止，已保留现场与录音。')

    def start_recording_player(self,image,player,total,*,retry_prefix=''):
        self.recording_press_origin=None
        failed=set()
        for attempt in range(1,START_ATTEMPTS+1):
            image,current=self.read_player(player)
            if current['timer'][1]!=total:raise RuntimeError('v2 起播时长变化')
            if current['control']=='pause':
                if confirmed_playback_start(current,total):return current
                raise PlaybackOriginMissed('v2 已播放但零点未绑定，保留后回零；不重复点击暂停。')
            if current['timer'][0] not in (0,total):raise PlaybackOriginMissed('v2 起播需真实零点')
            strategy='bound_button' if attempt==1 else 'relocated_button'
            # Wall clocks and JPEG noise elsewhere must not make an identical
            # failed button/action appear to be a new recovery strategy.
            key=(tuple(current['button']),current['control'],tuple(current['timer']),strategy)
            if key in failed:
                self.log('retry_suppressed',player=player['name'],attempt=attempt,reason='same_frame_same_button_same_failed_action')
                raise RuntimeError('v2 画面和动作未变化，不重复已失败点击；保留现场等待原因修复。')
            self.log('start_attempt',player=player['name'],attempt=attempt,button=current['button'],timer=current['timer'],strategy=strategy)
            cv2.imwrite(str(self.folder/f'v2_{player["name"]}_start_{attempt}.png'),image)
            def before():
                _,fresh=self.read_player(current)
                if fresh['control']=='pause':raise PlaybackOriginMissed('v2 点击前已播放，取消重复点击。')
                if fresh['timer'][0] not in (0,total):raise PlaybackOriginMissed('v2 点击前进度变化')
                self.recording_press_origin={'player':player['name'],'current':0,'total':total,'monotonic':time.monotonic()}
            try:self.click_player(image,current,before_press=before)
            except RuntimeError as exc:
                if str(exc)!='播放器定位变化或计时不可读，停止录音。':raise
                self.log('start_relocated_before_press',player=player['name'],attempt=attempt,error=str(exc),input_sent=False)
                image,player=self.find(player['name'])
                continue
            deadline=time.monotonic()+START_BUDGET
            while time.monotonic()<deadline:
                self.mouse.wait_observation(.2)
                _,observed=self.read_player(current)
                if confirmed_playback_start(observed,total) or confirmed_from_press(observed,total,self.recording_press_origin,time.monotonic()):
                    self.log('start_succeeded',player=player['name'],attempt=attempt,strategy=strategy,timer=observed['timer'])
                    if getattr(self,'v2_probe_on_start',False):
                        root=Path(__file__).resolve().parent
                        self.v2_probe_on_start=False
                        log=(self.folder/'alternate_capture_probe.log').open('w',encoding='utf-8')
                        try:self.v2_capture_probe=subprocess.Popen([str(root/'.venv/Scripts/python.exe'),'-X','utf8',
                            str(root/'scripts/probe_v2_capture_backends.py'),'--output',str(self.folder/'alternate_capture_probe.json')],
                            cwd=root,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                        finally:log.close()
                        self.log('alternate_capture_probe_started',player=player['name'],timer=observed['timer'])
                    return observed
                if observed['control']=='pause':raise PlaybackOriginMissed('v2 已起播但起点未绑定')
            failed.add(key)
            self.log('start_failed',player=player['name'],attempt=attempt,error='button_did_not_start_within_budget',strategy=strategy)
            if attempt<START_ATTEMPTS:
                image,player=self.find(player['name'])
                self.stop_capture();self.start_capture(player['name'],revision=f'v2_retry_{attempt}')
        raise RuntimeError('v2 已记录 5 次起播失败，停止重复点击。')

    def finish_capture(self,name,total,readings,source='host_loopback_v2'):
        self.stop_capture()
        info=json.loads((self.current_capture_folder/'capture_status.json').read_text(encoding='utf-8'))
        raw=self.current_capture_folder/'whole.wav'
        with wave.open(str(raw),'rb') as wav:
            seconds=wav.getnframes()/wav.getframerate()
            signal=any(wav.readframes(wav.getnframes()))
        covered=coverage(readings,total)
        if not signal or info.get('state')!='saved':
            self.log('capture_unusable',player=name,error='empty_or_silent_recording',device=info.get('device'))
            raise RuntimeError('v2 无有效音频：保存失败或全静音，保留文件，不重跑整题。')
        if min(seconds/total,covered['ratio'])<COVERAGE_THRESHOLD:
            raise RuntimeError('v2 本题实际录音覆盖不足 60%，已保留，不冒充完整录音。')
        shutil.copyfile(raw,self.folder/(name+'.wav'))
        identity_path=self.folder/'identity.json'
        if identity_path.exists() and dict(json.loads(identity_path.read_text(encoding='utf-8')))!=dict(self.identity):
            raise RuntimeError('v2 归档题号冲突，不发布当前录音。')
        identity_path.write_text(json.dumps(list(self.identity)),encoding='utf-8')
        metadata={'expected_seconds':total,'recorded_seconds':seconds,'readings':readings,
                  'complete_playback_observed':covered['start']==0 and covered['end']==total,
                  'coverage':covered,'source':source,'identity':dict(self.identity),
                  'audio_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
                  'boundary_note':'Player-clock coverage; remote audiovisual offset is not calibrated. No sample-accurate splice claimed.'}
        (self.folder/(name+'_playback.json')).write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        completed=getattr(self,'completed_player_epochs',{});completed[name]=getattr(self.mouse,'interference_count',0)
        self.completed_player_epochs=completed
        if name=='A':self.completed_a_scope={'identity':tuple(self.identity),'epoch':getattr(self.mouse,'interference_count',None),
                                           'revision':getattr(self,'player_action_revisions',{}).get('A',0)}
        self.log('capture_saved',player=name,coverage=covered,seconds=seconds,complete=metadata['complete_playback_observed'])

    def finish_replays(self,deadline):
        if self.replay_driver:
            self.replay_driver.queue.clear();self.replay_driver.active=None
            self.replay_driver.progress()
        self.v2_result_handoff=True;self.v2_result_handoff_at=time.monotonic()
        self.log('result_handoff',web_playback_left_running=True)

    def analyze_and_fill(self,resume=None):
        if not resume:
            from v2_parallel import prestart
            prestart(self)
        else:
            from audio_lab.overall_delivery_review import needs_completion
            cached=json.loads((self.folder/'conversation_review.json').read_text(encoding='utf-8'))
            if cached.get('audio_notes') and needs_completion(self.folder,cached):
                from v2_parallel import prestart
                prestart(self,cached=True)
        try:return super().analyze_and_fill(resume=resume)
        except RuntimeError as exc:
            details=self.folder/'v2_audio_child_error.json'
            if details.exists():
                error=json.loads(details.read_text(encoding='utf-8'))
                if error.get('type')=='AudioObservationUnavailable':
                    # Existing V2 nonrecoverable policy stops the automatic
                    # recovery loop; explicit retained-capture resume remains.
                    raise RuntimeError('v2 无有效音频模型输出：'+error['error']+
                                       ' 可点“接着做”，优先核验并复用本轮录音重试分析。') from exc
            raise

    def analysis_tick(self):
        from v2_gpu_handoff import foreground_tick
        if foreground_tick(self):return
        return super().analysis_tick()
