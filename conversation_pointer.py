"""Short cursor relocation that keeps playback evidence unobstructed."""
import math
import numpy as np


def page_scroll_point(image,players,*,rng=None,position=None):
    """Prefer a nearby clear page gutter, never a transcript's scroll pane."""
    height,width=image.shape[:2]
    y=int(height*(rng.uniform(.43,.61) if rng is not None else .5))
    candidates=[(int(width*.97),y)]
    # Only left-most card headings establish a page-left gutter. A cached B
    # or second reference alone cannot authorize a point inside another card.
    headers=[p['header'][0] for name,p in players.items() if name in ('A','Reference1')]
    if headers:
        left=int(min(headers)-60)
        if left>=max(90,width*.06):candidates.insert(0,(left,y))
    clear=[]
    for x,y in candidates:
        patch=image[max(0,y-8):min(height,y+8),max(0,x-8):min(width,x+8)]
        if patch.size and np.mean(np.min(patch,axis=2)>225)>=.97:clear.append((x,y))
    if not clear:return (width*.97,height*.5)
    if position is not None:return min(clear,key=lambda p:math.dist(p,position))
    return rng.choice(clear) if rng is not None else clear[0]


def nearby_clear_point(image,player,rng=None):
    height,width=image.shape[:2]
    bx,by,bw,bh=player['button'];hx,hy,hw,hh=player['header']
    origin=(bx+bw/2,by+bh/2)
    native=player.get('name','').startswith('Reference')
    cursor_width,cursor_height=(48,48) if native else (23,31)
    protected=[(hx-6,hy-6,hw+12,hh+12),(bx-6,by-6,bw+12,bh+12)]
    if by>hy+hh:protected.append((hx,hy+hh,max(1,width-hx),max(1,by-hy-hh)))
    candidates=[(origin[0]+dx,origin[1]+dy) for dx in (-90,-60,-35,0,35,60,90)
                for dy in (-70,-40,0,35,55,80)]
    candidates=sorted(candidates,key=lambda p:math.dist(origin,p))
    if rng is not None:
        # Vary short, already-safe clearances rather than always parking on
        # the same side or moving to a distant screen gutter.
        close=[p for p in candidates if math.dist(origin,p)<=100]
        far=[p for p in candidates if math.dist(origin,p)>100]
        rng.shuffle(close);candidates=close+far
    for x,y in candidates:
        left,top=int(x)-3,int(y)-3;right,bottom=int(x)+cursor_width,int(y)+cursor_height
        if left<2 or top<2 or right>=width-2 or bottom>=height-2:continue
        if any(left<px+pw and right>px and top<py+ph and bottom>py for px,py,pw,ph in protected):continue
        patch=image[top:bottom,left:right]
        if np.mean(np.min(patch,axis=2)>225)>=.985:return (int(x),int(y))
    if native:
        # Native icons can be completely hidden by the forwarded hand cursor.
        # A shaded native player need not have a nearly white nearby patch.
        # Move below/left of the bound row without clicking or covering it.
        x=max(3,min(width-cursor_width-3,bx-60));y=max(3,min(height-cursor_height-1,by+bh+18))
        left,top=x-3,y-3;right,bottom=x+cursor_width,y+cursor_height
        if (left>=0 and top>=0 and right<width and bottom<height
                and not any(left<px+pw and right>px and top<py+ph and bottom>py
                            for px,py,pw,ph in protected)):
            return (int(x),int(y))
    return None


def playback_ready_point(image,player):
    """Clear a seek playhead by approaching Play from below, without clicking."""
    x,y,w,h=player['button']
    point=(round(x+w/2),round(y+h+3))
    return point if 2<point[0]<image.shape[1]-25 and 2<point[1]<image.shape[0]-32 else nearby_clear_point(image,player)
