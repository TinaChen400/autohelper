"""Relocate an already discovered player after vertical scroll, without OCR."""
from copy import deepcopy
import cv2
import numpy as np


def relocate(flow,image,name):
    saved=getattr(flow,'player_pixel_cache',{}).get(name)
    if saved is None or saved['shape']!=image.shape:return None
    if saved['identity']!=tuple(getattr(flow,'identity',()) or ()):return None
    old=saved['player'];x,y,w,h=old['header']
    patch=saved['frame'][y:y+h,x:x+w]
    if patch.shape[:2]!=(h,w) or patch.std()<5:return None
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);template=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    left=max(0,x-4);right=min(image.shape[1],x+w+4)
    score=cv2.matchTemplate(gray[:,left:right],template,cv2.TM_CCOEFF_NORMED)
    _,peak,_,point=cv2.minMaxLoc(score);px,py=point;px+=left
    from player_visual_profiles import same_text_pixels
    if peak<.995 or not same_text_pixels(image[py:py+h,px:px+w],patch):return None
    other=score.copy();other[max(0,py-h):py+h+1,:]=-1
    _,alternate,_,alternative=cv2.minMaxLoc(other)
    if alternate>.98:
        ax,ay=alternative;ax+=left
        if same_text_pixels(image[ay:ay+h,ax:ax+w],patch):return None
    dx,dy=px-x,py-y
    player=deepcopy(old)
    for key in ('header','button'):
        a,b,c,d=player[key];player[key]=(a+dx,b+dy,c,d)
    bx,by,bw,bh=player['button']
    if bx<0 or by<0 or bx+bw>image.shape[1] or by+bh>image.shape[0]*.82:return None
    if '_pixel_box' in player:
        a,b,c,d=player['_pixel_box'];player['_pixel_box']=(a+dx,b+dy,c+dx,d+dy)
    clocks=getattr(flow,'player_clock_templates',{});clock=clocks.get(name)
    if clock is not None:
        clock=deepcopy(clock)
        for key in ('box','timer'):
            a,b,c,d=clock[key];clock[key]=(a+dx,b+dy,c+dx,d+dy)
        for _,p in clock['states']:
            for key in ('header','button'):
                a,b,c,d=p[key];p[key]=(a+dx,b+dy,c,d)
            if '_pixel_box' in p:
                a,b,c,d=p['_pixel_box'];p['_pixel_box']=(a+dx,b+dy,c+dx,d+dy)
        clocks[name]=clock
    from player_pixel_cache import remember
    remember(flow,image,player)
    flow.player_layout_track_hits=getattr(flow,'player_layout_track_hits',0)+1
    return player
