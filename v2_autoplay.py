"""First-listen A->B transition: observe automatic playback, never press B."""
import time

def wait_for_b(flow):
    began=time.monotonic();identity=tuple(flow.identity)
    epoch=getattr(flow.mouse,'interference_count',None)
    capture=flow.capture;total=None;zero=None;observations=[]
    def guard():
        flow.mouse.check()
        if tuple(flow.identity)!=identity or (type(epoch) is int and flow.mouse.interference_count!=epoch):
            raise RuntimeError('v2 自动接播期间题号或人工操作变化，保留录音。')
        if flow.capture is not capture or capture.poll() is not None:
            raise RuntimeError('v2 B自动接播录音未运行，不能接纳已播放状态。')
    while True:
        guard()
        _,b=flow.find_visible_player('B',verify_identity=False)
        guard()
        now=time.monotonic();position,duration=b['timer']
        if b['name']!='B' or duration<=0 or (total is not None and total!=duration):
            raise RuntimeError('v2 自动接播B角色或时长变化，保留现场。')
        total=duration;observations.append({'current':position,'control':b['control'],'monotonic':now})
        if position==0 and b['control'] in ('play b','pause') and zero is None:
            zero={'player':'B','current':0,'total':total,'monotonic':now,
                  'evidence_kind':'observed_B_zero_with_capture_active_before_autoplay'}
        if b['control']=='pause':
            if zero and position>now-zero['monotonic']+2.25:
                raise RuntimeError('v2 自动接播B进度超过实际等待，不能推定零点覆盖。')
            origin=zero or {'player':'B','current':position,'total':total,'monotonic':now,
                           'evidence_kind':'observed_automatic_B_playback_partial_start'}
            flow.log('first_listen_autoplay_adopted',player='B',position=position,
                     button_input_sent=False,zero_observed=zero is not None,observations=observations,
                     seconds=now-began)
            return b,origin
        if b['control']!='play b' or position!=0:
            raise RuntimeError('v2 首听B自动接播状态不符，未点击或回零。')
        if now-began>=10:
            flow.log('first_listen_autoplay_timeout',player='B',observations=observations,button_input_sent=False)
            raise RuntimeError('v2 A结束后B自动接播10秒未启动；保留录音，未点击Play B。')
        flow.mouse.wait_observation(.2)
