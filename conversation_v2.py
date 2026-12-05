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
        self.fast_reference_start=False
        self.mouse.context_wait_seconds=10

    def top(self):
        saved=getattr(self,'_v2_start_view',None)
        if saved is not None:
            self._v2_start_view=None
            return saved
        return super().top()
    def log(self,event,**fields):
        return record(event,folder=self.folder,identity=self.identity,**fields)

    def status(self,text):
        super().status(text)
        if any(s in text for s in ('失败','停止','暂停','未响应','遮挡','失去焦点','恢复')):
            self.log('status_interruption',detail=text)

    def run(self):
        self.log('attempt_started',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            from v2_policy import recognize
            self.status('v2 先认识题型：关键词和语义组合匹配 60%，同时关联本题。')
            from v2_page_scan import scan
            view=scan(self)
            score=self.v2_scan_report['recognition']
            self.log('task_type_recognized',**score)
            if not score['accepted']:
                raise RuntimeError('v2 当前页面未匹配整体偏好理由题或存在独立维度冲突；保留现场，不套用本分支。')
            self._v2_start_view=view
            result=super().run()
            self.log('attempt_finished',advanced=result)
            return result
        except BaseException as exc:
            exception('attempt_stopped',exc,folder=self.folder,identity=self.identity,
                      stage=getattr(self,'v2_stage','unknown'))
            try:cv2.imwrite(str(self.folder/'v2_stop.png'),self.grab(self.hwnd)[0])
            except Exception:pass
            raise
        finally:
            proc=getattr(self,'v2_prestarted_process',None)
            if proc is not None and proc.poll() is None:
                from model_process import stop_owned_tree
                stop_owned_tree(proc)

    def mark_phase(self,phase):
        self.v2_stage=phase;super().mark_phase(phase);self.log('phase_started',stage=phase)

    def ensure_listening_started(self,initial=None,_gate_retry=0):
        view=self.observe() if initial is None else initial
        if getattr(self,'_v2_gate_capture_active',False):
            return super().ensure_listening_started(view,_gate_retry=_gate_retry)
        initial_a=view[2].get('A',{})
        gate=start_listening_button(view[1],view[2]) if initial_a.get('timer',(1,1))[0]==0 and initial_a.get('control')=='play a' else None
        if gate is None:return super().ensure_listening_started(view,_gate_retry=_gate_retry)
        # First-listen unlocking is real playback, not disposable warm-up.
        # Open the recorder BEFORE the one Start listening click.
        self._v2_gate_capture_active=True
        try:
            self.start_capture('A')
            began=time.monotonic()
            origin={'current':0,'total':view[2]['A']['timer'][1],'monotonic':began,
                    'evidence_kind':'verified_zero_before_start_gate'}
            super().ensure_listening_started(view,_gate_retry=_gate_retry)
            _,a=self.find_visible_player('A',verify_identity=False)
            self.durations['A']=a['timer'][1]
            rows=[origin,*self.wait_end(a,recording=True,origin_confirmed=True,origin_reading=origin)]
            self.finish_capture('A',a['timer'][1],rows)
            self.v2_first_captures={'A'}
            # Open B capture before localizing its automatic playback. Never
            # click an already running B or bypass its first-listen lock.
            self.start_capture('B')
            _,b=self.find_visible_player('B',verify_identity=False)
            self.durations['B']=b['timer'][1]
            if b['control']!='pause':
                if b['control']!='play b' or b['timer'][0]!=0:
                    raise RuntimeError('v2 首听 B 尚未自动播放且控件未解锁，保留 A；未猜测点击。')
                image,b=self.read_player(b)
                b=self.start_recording_player(image,b,b['timer'][1])
            self.log('first_listen_autoplay_adopted',player='B',position=b['timer'][0])
            origin={'current':b['timer'][0],'total':b['timer'][1],'monotonic':time.monotonic(),
                    'evidence_kind':'observed_automatic_B_playback'}
            rows=[origin,*self.wait_end(b,recording=True,origin_confirmed=True,origin_reading=origin)]
            self.finish_capture('B',b['timer'][1],rows)
            self.v2_first_captures.add('B')
        finally:self._v2_gate_capture_active=False

    def record(self,name):
        if name in getattr(self,'v2_first_captures',set()):
            self.log('first_listen_capture_reused',player=name)
            return
        return super().record(name)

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
        baseline=origin_reading or {'current':player['timer'][0],'monotonic':time.monotonic()}
        while not self.event.is_set():
            _,current=self.read_player(player);now=time.monotonic()
            elapsed,duration=current['timer']
            if duration!=total:raise RuntimeError('v2 播放时长改变，保留本题录音。')
            row={'current':elapsed,'total':total,'control':current['control'],'monotonic':now}
            rows.append(row)
            if previous is None or elapsed!=previous:changed=now
            if previous is not None and elapsed<previous:raise RuntimeError('v2 播放计时倒退，保留录音。')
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
            self.click_player(image,current,before_press=before)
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
        self.log('result_handoff',web_playback_left_running=True)

    def analyze_and_fill(self,resume=None):
        if not resume:
            from v2_parallel import prestart
            prestart(self)
        return super().analyze_and_fill(resume=resume)
