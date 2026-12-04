"""One observed-playhead drag after a verified click failed to rewind."""
def rewind(flow,image,player,total):
    from conversation_listening import timeline_box,seek_target
    from player_timeline_state import progress_marker
    if (player.get('name') not in ('A','B') or player['timer'][1]!=total
            or player['control']=='pause' or not isinstance(getattr(flow,'identity',None),(tuple,list))
            or not all(str(dict(flow.identity).get(k,'')).isdigit() for k in ('prompt','run'))
            or not flow.same_identity_pixels(image)):return None
    marker=progress_marker(image,player)
    if marker is None:return None
    fraction,bar=marker
    if fraction<.015:
        if player['timer']!=(0,total):return None
        # A late click acknowledgement may be the last outer observation.
        # Confirm that real zero once more rather than playing it to the end.
        flow.mouse.wait_observation(.2)
        fresh,current=flow.read_player(player)
        return (fresh,current) if current['timer']==(0,total) and current['control']!='pause' and flow.same_identity_pixels(fresh) else None
    x,y,w,h=bar
    point=x+fraction*w
    start=(point-1,y+max(1,h//2-1)-1,3,3)
    target=seek_target(bar,0,total)
    def verify():
        fresh,current=flow.read_player(player)
        actual=progress_marker(fresh,current)
        new_bar=timeline_box(fresh,current)
        # Our cursor can cover the previously measured playhead. The fresh
        # paused control/timer and unchanged actual strip must still agree;
        # if the marker remains visible, its position must agree as well.
        if (current['name']!=player['name'] or current['timer']!=player['timer'] or current['control']=='pause'
                or not flow.same_identity_pixels(fresh) or new_bar is None
                or max(abs(a-b) for a,b in zip(bar,new_bar))>4
                or actual is not None and abs(actual[0]-fraction)*w>4):
            raise RuntimeError('拖动归零前题号、播放头或波形变化，未按旧位置拖动。')
    flow.status(player['name']+' 点击归零未响应：按已识别播放头拖回起点并核验，不等待整段重播。')
    flow.mouse.drag_box(start,target,image.shape,before_press=verify)
    flow.note_player_action(player['name'])
    from conversation_pointer import playback_ready_point
    clear=playback_ready_point(image,player)
    if clear is not None:flow.mouse.move(clear,image.shape,quick=True)
    confirmed=0
    for _ in range(8):
        flow.mouse.wait_observation(.2)
        fresh,current=flow.read_player(player)
        if current['timer']==(0,total) and current['control']!='pause':
            confirmed+=1
            if confirmed==2:
                from audio_lab.durable_io import write_json
                folder=getattr(flow,'folder',None)
                if folder is not None:write_json(folder/('drag_rewind_'+player['name']+'.json'),
                    {'identity':flow.identity,'observed_playhead_fraction':fraction,
                     'waveform':bar,'zero_verified_twice':True,'total':total})
                return fresh,current
        else:confirmed=0
    return None
