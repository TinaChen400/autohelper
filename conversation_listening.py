"""Pure replay planning and screenshot-derived timeline geometry."""
from dataclasses import asdict,dataclass


def conversation_durations(durations):
    """Reference inputs coexist with A/B; replay only the conversation pair."""
    if not {'A','B'}<=set(durations) or set(durations)-{'A','B','Reference1','Reference2'}:
        raise ValueError('需要两段有效的完整播放器时长。')
    pair={name:durations[name] for name in ('A','B')}
    if any(not 0<float(v)<=300 for v in pair.values()):
        raise ValueError('需要两段有效的完整播放器时长。')
    return pair


@dataclass(frozen=True)
class Replay:
    id: str
    player: str
    kind: str
    start: float
    end: float
    reason: str

    def to_dict(self):return asdict(self)


def background_replays(durations,round_index=0,*,rng=None):
    """One paired short-listening round while immutable audio is analyzed."""
    durations=conversation_durations(durations)
    suffix=('_'+str(round_index)) if round_index else ''
    if rng is not None:
        actions=[]
        for name in ('A','B'):
            total=float(durations[name])
            seconds=min(total,round(rng.uniform(3.,7.),2))
            start=round(rng.uniform(0.,max(0.,total-seconds)),2)
            actions.append(Replay(name+'_background'+suffix,name,'background_short',start,
                min(total,start+seconds),'random_waiting_time_listening'))
        return actions
    return [Replay(name+'_background'+suffix,name,'background_short',0.,min(4.,float(durations[name])),
                   'parallel_real_listening') for name in ('A','B')]


def requested_short_replays(request,durations):
    """Optional, paired A/B checks, never a mandatory extra listening pass."""
    players=request.get('players',[])
    if not isinstance(players,list) or not players or not set(players)<={'A','B'}:
        raise ValueError('复核请求需指定有效的 A/B 播放器。')
    durations=conversation_durations(durations)
    ranges=request.get('segments')
    if ranges is not None:
        if request.get('timebase')!='player_seconds' or set(ranges)!={'A','B'}:
            raise ValueError('指定片段需有 A/B 两侧已核验的播放器时间，不能猜录音与网页的偏移。')
    actions=[]
    first=players[0]
    for n in (first,'B' if first=='A' else 'A'):
        start,end=(ranges[n] if ranges is not None else (0.,min(4.,float(durations[n]))))
        if not 0<=start<end<=float(durations[n]):raise ValueError('复核片段超出播放器时长。')
        actions.append(Replay(n+'_requested_short',n,'background_short',float(start),min(float(end),float(start)+4.),'requested_comparison_check'))
    return actions


def initial_replays(durations):
    durations=conversation_durations(durations)
    short=[];long=[]
    for name in ('A','B'):
        total=float(durations[name])
        # Very short clips only need one complete replay, not two identical clicks.
        if total>8:
            short.append(Replay(name+'_short',name,'short',0.,min(7.,total*.35),'opening_comparison'))
        long.append(Replay(name+'_long',name,'long',0.,min(total,45.),'extended_interaction'))
    return short+long


def judgment_replays(request,durations):
    players=request.get('players',[])
    if not isinstance(players,list) or not set(players)<={'A','B'} or len(players)!=len(set(players)):
        raise ValueError('Invalid judgment replay request')
    return [Replay(name+'_judgment_recheck',name,'judgment_recheck',0.,min(float(durations[name]),45.),'uncertain_judgment_review') for name in players]


def suspicious_replays(detector_report,durations,alignment=None):
    """At most one additional replay per side; unaligned audio uses a long replay."""
    model=detector_report.get('models',{}).get('pella',{}).get('inputs',{})
    actions=[]
    for name in ('A','B'):
        windows=[w for w in model.get(name,{}).get('windows',[]) if w.get('fake_score',0)>=.9
                 and w.get('energy_active_fraction',0)>=.5]
        # Adjacent overlapping high-score windows constitute a review cue,
        # never proof that the recording is synthetic.
        windows.sort(key=lambda w:w['start'])
        pairs=[(a,b) for a,b in zip(windows,windows[1:]) if b['start']<=a['end'] and b['start']>a['start']]
        if not pairs:continue
        a,b=max(pairs,key=lambda pair:min(pair[0]['fake_score'],pair[1]['fake_score']))
        mapping=(alignment or {}).get(name,{})
        if mapping.get('verified') is True:
            offset=float(mapping['audio_seconds_at_player_zero'])
            start=max(0.,a['start']-offset-1.)
            end=min(float(durations[name]),b['end']-offset+1.)
            if end-start<2:continue
            kind='focused';reason='adjacent_detector_cues_verified_time_mapping'
        else:
            start=0.;end=min(float(durations[name]),45.)
            kind='long';reason='detector_cue_time_mapping_unverified_use_long_replay'
        actions.append(Replay(name+'_suspect',name,kind,start,end,reason))
    return actions


def audio_focus_windows(detector_report,durations):
    """Audio-file times only: detector cues can guide local re-analysis directly."""
    result={name:[round(total*.2,3),round(total*.8,3)] for name,total in durations.items()}
    inputs=detector_report.get('models',{}).get('pella',{}).get('inputs',{})
    for name,total in durations.items():
        cues=sorted((w for w in inputs.get(name,{}).get('windows',[]) if w.get('fake_score',0)>=.9
                    and w.get('energy_active_fraction',0)>=.5),key=lambda w:w['start'])
        pairs=[(a,b) for a,b in zip(cues,cues[1:]) if a['start']<b['start']<=a['end']]
        if pairs:
            a,b=max(pairs,key=lambda p:min(p[0]['fake_score'],p[1]['fake_score']))
            result[name]=[max(0.,a['start']-1.),min(total,b['end']+1.)]
    return result


def timeline_box(image,player):
    """Find the actual cyan/purple waveform between its heading and button."""
    import cv2
    import numpy as np
    x,y,w,h=player['header']; bx,by,bw,bh=player['button']
    top=y+h;bottom=by
    if bottom-top<8:return None
    left=max(0,x-12);right=image.shape[1]-1
    crop=image[top:bottom,left:right]
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    mask=((hsv[:,:,0]>=75)&(hsv[:,:,0]<=165)&(hsv[:,:,1]>25)&(hsv[:,:,2]>90)).astype(np.uint8)*255
    original=mask.copy()
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,max(9,round(image.shape[1]*.025))),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for contour in contours:
        cx,cy,cw,ch=cv2.boundingRect(contour)
        ink=np.argwhere(original[cy:cy+ch,cx:cx+cw]>0)
        if not len(ink):continue
        low_y,low_x=ink.min(axis=0);high_y,high_x=ink.max(axis=0)
        cx+=int(low_x);cy+=int(low_y);cw=int(high_x-low_x+1);ch=int(high_y-low_y+1)
        box=(cx+left,cy+top,cw,ch)
        if cw>image.shape[1]*.28 and 5<=ch<=max(40,h*2) and abs(box[0]-x)<25:
            boxes.append(box)
    if len(boxes)==1:return boxes[0]
    if boxes:return None
    # A hover cursor or button shadow can join the waveform's contour and
    # make its bounding box too tall. Locate the dense horizontal strip in
    # the original color mask, excluding those sparse protrusions.
    rows=np.flatnonzero(np.count_nonzero(original,axis=1)>image.shape[1]*.28)
    groups=np.split(rows,np.where(np.diff(rows)>1)[0]+1) if len(rows) else []
    strips=[]
    for group in groups:
        if not 5<=len(group)<=max(40,h*2):continue
        band=original[group[0]:group[-1]+1]
        columns=np.flatnonzero(np.count_nonzero(band,axis=0)>=max(3,len(group)*.35))
        if not len(columns):continue
        l,r=int(columns[0]),int(columns[-1])
        if r-l>image.shape[1]*.28 and abs(l+left-x)<25:
            strips.append((l+left,int(group[0])+top,r-l+1,len(group)))
    return strips[0] if len(strips)==1 else None


def seek_target(bar,start,total):
    if not 0<=start<total:raise ValueError('复听起点超出播放器。')
    x,y,w,h=bar
    point=x+w*start/total
    # Click inside the interactive strip, not its antialiased bottom border.
    return (max(x+1,min(x+w-4,point)),y+max(1,h//2-1),3,2)
