"""Reuse verified player states only when their entire observed row is identical.

The timer is part of the fingerprint. No inferred progress or stale playing
state is returned when even one pixel changes. Scrolling falls back to OCR.
"""
from copy import deepcopy
import numpy as np


def region(image,player):
    if '_pixel_box' in player:return tuple(player['_pixel_box'])
    x,y,w,h=player['header'];bx,by,bw,bh=player['button']
    return (max(0,int(x)-10),max(0,int(y)-6),
        min(image.shape[1],int(max(x+w+15,bx+bw+230))),min(image.shape[0],int(by+bh+16)))


def remember(flow,image,player,*,state_verified=False):
    if not {'name','header','button','timer','control'}<=player.keys():return
    box=region(image,player);x,y,r,b=box
    if r<=x or b<=y:return
    cache=getattr(flow,'player_pixel_cache',{})
    previous=cache.get(player['name'],{})
    history=list(previous.get('history',()))
    if previous.get('state_verified'):
        history.append({k:v for k,v in previous.items() if k not in ('history','frame')})
    # Replay/seek returns to already observed states. Keep a bounded history,
    # rather than discarding the verified zero/paused state on every timer tick.
    unique=[]
    for entry in reversed(history):
        if entry['identity']!=tuple(getattr(flow,'identity',()) or ()):continue
        if any(entry['box']==other['box'] and np.array_equal(entry['pixels'],other['pixels']) for other in unique):continue
        unique.append(entry)
        if len(unique)==32:break
    cache[player['name']]={'box':box,'pixels':image[y:b,x:r].copy(),'frame':image.copy(),'shape':image.shape,
        'state_verified':state_verified,
        'identity':tuple(getattr(flow,'identity',()) or ()),'player':deepcopy(player),'history':list(reversed(unique))}
    flow.player_pixel_cache=cache


def lookup(flow,image,anchor,*,require_state=True):
    cache=getattr(flow,'player_pixel_cache',{})
    saved=cache.get(anchor['name'])
    if not isinstance(saved,dict) or saved['shape']!=image.shape:return None
    for entry in [saved]+list(reversed(saved.get('history',()))):
        if require_state and not entry.get('state_verified'):continue
        if entry['identity']!=tuple(getattr(flow,'identity',()) or ()):continue
        if entry['shape']!=image.shape or entry['box']!=region(image,anchor):continue
        x,y,r,b=entry['box']
        if np.array_equal(entry['pixels'],image[y:b,x:r]):return deepcopy(entry['player'])
    return None
