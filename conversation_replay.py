"""Tick-driven webpage replay; model subprocesses keep running independently."""
import time
from conversation_listening import timeline_box,seek_target


class PauseAlreadySettled(RuntimeError):
    pass


class PlaybackPauseUnresponsive(RuntimeError):
    """Verified pause retries were exhausted without stopping playback."""


class ReplayDriver:
    def __init__(self,flow,actions,clock=time.monotonic,*,check_replay_context=True,short_pause_rng=None):
        self.flow=flow;self.queue=list(actions);self.clock=clock
        self.check_replay_context=check_replay_context
        self.active=None;self.completed=[];self.seen={a.id for a in actions}
        self.merged=[]
        self.short_pause_rng=short_pause_rng;self.next_replay_at=0.

    @property
    def pending(self):return self.active is not None or bool(self.queue)

    def extend(self,actions):
        for action in actions:
            if action.id not in self.seen:
                waiting=list(self.queue)
                if self.active is not None:waiting.append(self.active['action'])
                covered=next((old for old in waiting if old.player==action.player
                    and old.start==action.start and old.end==action.end),None)
                if covered is not None:
                    self.merged.append({'id':action.id,'covered_by':covered.id,'reason':action.reason})
                else:self.queue.append(action)
                self.seen.add(action.id)
        self.progress()

    def progress(self):
        callback=getattr(self.flow,'save_replay_progress',None)
        if callback:callback({'pending':[a.to_dict() for a in self.queue],
            'active':{k:v.to_dict() if k=='action' else v for k,v in (self.active or {}).items()},
            'completed':self.completed,'merged_requests':self.merged})

    def checked(self,anchor):
        guard=getattr(self.flow,'guard_replay_action',None)
        if guard and self.check_replay_context:guard()
        image,current=self.flow.read_player(anchor)
        if current['timer'][1]!=anchor['timer'][1]:raise RuntimeError('复听时长变化，停止。')
        return image,current

    def pause(self,anchor,*,finish_near_end=False):
        image,current=self.checked(anchor)
        self.last_pause_image=image
        def finish(current):
            self.flow.wait_end(current)
            image,ended=self.checked(anchor)
            self.last_pause_image=image
            if 'pause' in ended['control'] or ended['timer'][0]!=ended['timer'][1]:
                raise RuntimeError('等待旧播放结束后未核验到停止状态。')
            return ended
        if 'pause' in current['control']:
            if finish_near_end and current['timer'][1]-current['timer'][0]<=3:
                return finish(current)
            settled=[]
            def still_playing():
                fresh_image,fresh=self.checked(anchor)
                self.last_pause_image=fresh_image
                if ('pause' not in fresh['control'] or
                        finish_near_end and fresh['timer'][1]-fresh['timer'][0]<=3):
                    settled.append(fresh);raise PauseAlreadySettled()
            try:self.click_control(image,current,still_playing)
            except PauseAlreadySettled:
                return finish(settled[0]) if 'pause' in settled[0]['control'] else settled[0]
            for _ in range(16):
                self.flow.mouse.wait(.15)
                image,current=self.checked(anchor)
                self.last_pause_image=image
                if 'pause' not in current['control']:return current
            if not getattr(self,'pause_retrying',False):
                # Only retry after sixteen fresh observations still show the
                # same player running. The recursive entry rereads state, so
                # a late successful pause is never toggled back to Play.
                self.pause_retrying=True
                try:return self.pause(anchor,finish_near_end=finish_near_end)
                finally:self.pause_retrying=False
            raise PlaybackPauseUnresponsive('复听暂停点击经一次核验补点后仍未生效，停止而不继续叠加播放。')
        return current

    def click_control(self,image,player,before_press):
        click=getattr(self.flow,'click_player',None)
        if click is not None:click(image,player,before_press=before_press)
        else:self.flow.mouse.click_box(player['button'],image.shape,before_press=before_press)

    def begin(self,action):
        self.flow.verify_replay_identity()
        other='B' if action.player=='A' else 'A'
        _,other_player=self.flow.find(other);self.pause(other_player)
        image,player=self.flow.find(action.player);self.pause(player)
        image,player=self.checked(player)
        total=player['timer'][1]
        if (action.kind=='background_short' and action.start==0 and player['timer'][0]==total
                and player['control']=='play '+action.player.lower()):
            def still_ended():
                _,fresh=self.checked(player)
                if fresh['timer']!=(total,total) or fresh['control']!='play '+action.player.lower():
                    raise RuntimeError('短听起播前状态变化。')
            now=self.clock()
            self.active={'action':action,'anchor':player,'phase':'restarting','phase_started':now,
                'deadline':now+action.end+20,'last_progress':now,'previous':None,'readings':[]}
            self.click_control(image,player,still_ended)
            self.flow.status('并行短听 '+action.player+'：直接重播已结束的音频。')
            self.progress();return
        bar=timeline_box(image,player)
        if bar is None:raise RuntimeError('未唯一识别真实波形条，不能猜坐标跳播。')
        total=player['timer'][1]
        if not 0<=action.start<action.end<=total:raise RuntimeError('复听范围超出当前音频。')
        def verify_seek():
            fresh,current=self.checked(player)
            new=timeline_box(fresh,current)
            if new is None or max(abs(a-b) for a,b in zip(bar,new))>4:
                raise RuntimeError('跳播前波形条位置变化。')
        self.flow.mouse.click_box(seek_target(bar,action.start,total),image.shape,before_press=verify_seek)
        now=self.clock()
        self.active={'action':action,'anchor':player,'phase':'seeking','phase_started':now,
                     'deadline':now+(action.end-action.start)+20,'last_progress':now,'previous':None,'readings':[]}
        self.flow.status('复听 '+action.player+' · '+action.kind+' · '+str(round(action.start,1))+'–'+str(round(action.end,1))+' 秒')
        self.progress()

    def tick(self):
        if self.flow.event.is_set():raise RuntimeError('已取消复听。')
        if self.active is None:
            if self.clock()<self.next_replay_at:return
            if self.queue:
                action=self.queue.pop(0)
                try:self.begin(action)
                except Exception:
                    # begin can yield to manual input before active is set.
                    # Keep the unverified interval for a fresh bound retry.
                    if self.active is None:self.queue.insert(0,action)
                    raise
            return
        active=self.active;action=active['action'];now=self.clock()
        if now>active['deadline']:raise RuntimeError('复听超过期限，停止。')
        image,player=self.checked(active['anchor']);elapsed,total=player['timer']
        active['readings'].append({'at':now,'current':elapsed,'total':total,'control':player['control']})
        phase=active['phase']
        if phase=='restarting':
            if player['control']=='pause' and 0<=elapsed<=3:
                active.update(phase='playing',phase_started=now,previous=elapsed,last_progress=now)
                self.progress();return
            if now-active['phase_started']>6:raise RuntimeError('直接重播未核验从零开始。')
            return
        if phase=='seeking':
            if abs(elapsed-action.start)>2:
                if now-active['phase_started']>6:raise RuntimeError('点击波形后未到达复听起点。')
                return
            if 'pause' not in player['control']:
                def still_paused():
                    _,fresh=self.checked(active['anchor'])
                    if 'pause' in fresh['control']:raise RuntimeError('起播前状态变化。')
                self.click_control(image,player,still_paused)
                active.update(phase='starting',phase_started=now)
            else:active.update(phase='playing',phase_started=now)
            active['previous']=elapsed;active['last_progress']=now;self.progress();return
        if phase=='starting':
            if 'pause' not in player['control']:
                if now-active['phase_started']>6:
                    if active.get('start_retry_count',0)>=1:raise RuntimeError('复听播放点击经一次核验补点后仍未成功。')
                    def still_idle():
                        _,fresh=self.checked(active['anchor'])
                        if 'pause' in fresh['control']:raise PauseAlreadySettled()
                        if abs(fresh['timer'][0]-action.start)>2:
                            raise RuntimeError('恢复播放前进度变化，未补点。')
                    try:self.click_control(image,player,still_idle)
                    except PauseAlreadySettled:pass
                    active['start_retry_count']=1;active['phase_started']=self.clock()
                return
            active.update(phase='playing',phase_started=now);self.progress()
        if active['previous'] is not None and elapsed<active['previous']:
            raise RuntimeError('复听进度意外重置。')
        if elapsed!=active['previous']:active['last_progress']=now
        active['previous']=elapsed
        if now-active['last_progress']>15:raise RuntimeError('复听计时停滞。')
        if elapsed>=action.end:
            paused=self.pause(active['anchor'])
            elapsed,total=paused['timer']
            # A can automatically start B on completion; stop that autoplay
            # before declaring this isolated replay complete.
            if action.player=='A' and elapsed==total:
                _,other=self.flow.find('B');self.pause(other)
            self.completed.append({**action.to_dict(),'verified_end':elapsed,'readings':active['readings']})
            if action.kind=='background_short' and self.short_pause_rng is not None:
                self.next_replay_at=self.clock()+self.short_pause_rng.uniform(.4,1.2)
            self.active=None;self.progress()

    def stop(self):
        if self.active is not None and not self.flow.event.is_set():
            self.pause(self.active['anchor'])
            self.active=None;self.progress()

    def stop_fast(self):
        """Ready-result cleanup using fresh cached pixels, never new OCR."""
        previous=getattr(self.flow,'replay_settling',False)
        self.flow.replay_settling=True
        try:return self._stop_fast()
        finally:self.flow.replay_settling=previous

    def _stop_fast(self):
        if self.active is None or self.flow.event.is_set():return
        guard=getattr(self.flow,'guard_replay_action',None)
        if guard:guard()
        from player_timeline_state import read
        anchor=self.active['anchor']
        image=self.flow.grab(self.flow.hwnd)[0]
        current=read(self.flow,image,anchor)
        if current is None:raise RuntimeError('短复播暂停状态暂未读清，交还前台，不追加识别。')
        if current['control']=='pause':
            def still_playing():
                fresh=self.flow.grab(self.flow.hwnd)[0]
                observed=read(self.flow,fresh,anchor)
                if observed is None:raise RuntimeError('短复播暂停前状态变化，未猜测点击。')
                if observed['control']!='pause':raise PauseAlreadySettled()
            try:self.click_control(image,current,still_playing)
            except PauseAlreadySettled:pass
            for _ in range(6):
                fresh=self.flow.grab(self.flow.hwnd)[0]
                observed=read(self.flow,fresh,anchor)
                if observed is not None and observed['control']!='pause':break
                self.flow.mouse.wait_observation(.1)
            else:raise RuntimeError('网页短听暂停未确认，保留结果和播放器状态。')
        if anchor['name']=='A' and current['timer'][0]>=current['timer'][1]-1:
            saved=getattr(self.flow,'player_pixel_cache',{}).get('B')
            if saved is None:raise RuntimeError('A 接近结束，B 自动接播状态尚未核验。')
            self.active={'anchor':saved['player']}
            self._stop_fast()
        self.active=None;self.progress()
