"""Exact local glyph/control profiles learned from archived, decoded pixels."""
import json
from pathlib import Path
import cv2
import numpy as np

PATH=Path(__file__).resolve().parent/'assets/player_visual_profiles.json'


def dark_button_bounds(image,box):
    x,y,w,h=box;gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    left=max(0,x-24);right=min(image.shape[1],x+w+24);cx=x+w/2;cy=y+h/2
    runs=[]
    for row in (y-2,y-1,y+2,y+h-3,y+h+1):
        if not 0<=row<image.shape[0]:continue
        mask=(gray[row:row+1,left:right]<65).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((1,min(9,max(5,h//2))),np.uint8))[0]
        columns=np.flatnonzero(mask);groups=np.split(columns,np.flatnonzero(np.diff(columns)>1)+1)
        for group in groups:
            if len(group)>=max(22,w*.7) and len(group)<=150 and left+group[0]<=cx<=left+group[-1]:runs.append((left+int(group[0]),left+int(group[-1])))
    if len(runs)<2:return None
    a,b=map(int,np.median(runs,axis=0));vertical=[]
    for col in (a+2,b-2):
        top=max(0,y-15);bottom=min(image.shape[0],y+h+20)
        rows=np.flatnonzero(gray[top:bottom,col]<65);groups=np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)
        for group in groups:
            if 15<=len(group)<=60 and top+group[0]<=cy<=top+group[-1]:vertical.append((top+int(group[0]),top+int(group[-1])))
    if len(vertical)<2:return None
    t,d=map(int,np.median(vertical,axis=0))
    if np.mean(gray[t:d+1,a:b+1]<120)<.6:return None
    return a,t,b-a+1,d-t+1


def button_mask(image,player):
    from conversation_ocr import button_bounds
    x,y,w,h=player['button']
    q=np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
    bounds=dark_button_bounds(image,player['button'])
    if bounds is None:bounds=button_bounds(image,q)
    if bounds is None:
        # Native pale Pause/Resume buttons need not have a detectable border.
        # Read only the previously discovered label neighbourhood.
        left=max(0,x-3);top=max(0,y-3)
        patch=cv2.cvtColor(image[top:min(image.shape[0],y+h+4),left:min(image.shape[1],x+max(w+24,65))],cv2.COLOR_BGR2GRAY)
        ink=patch<160
        rows=np.flatnonzero(ink.sum(axis=1)>=3)
        bands=np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)
        bands=[band for band in bands if len(band)>=5]
        if not bands:return None
        band=bands[0];ink=ink[band[0]:band[-1]+1]
        columns=np.flatnonzero(ink.any(axis=0))
        words=np.split(columns,np.flatnonzero(np.diff(columns)>=5)+1)
        words=[word for word in words if len(word)>=6 and word[0]<12]
        if len(words)!=1:return None
        word=words[0];mask=ink[:,word[0]:word[-1]+1]
        ys,xs=np.where(mask)
        if not len(xs):return None
        # Keep only the label band: the hand pointer starts below it during
        # before_press, and the gray timer is a separate word to its right.
        return mask[ys.min():ys.max()+1,xs.min():xs.max()+1].copy(),(x,y,w,h)
        bounds=(x,y,w,h)
    else:
        x,y,w,h=bounds
        patch=cv2.cvtColor(image[y+4:y+h-4,x+4:x+w-4],cv2.COLOR_BGR2GRAY)
    if not patch.size:return None
    if np.median(patch)<120:
        # H264 often lowers the white label to gray. A fixed >190 cutoff
        # discarded whole strokes; separate the two observed color clusters.
        _,binary=cv2.threshold(patch,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        mask=binary>0
    else:mask=patch<160
    # A hand pointer can enter the lower button padding during before_press.
    # Its separate ink band must not become part of the learned word.
    occupied=np.flatnonzero(mask.any(axis=1))
    bands=np.split(occupied,np.flatnonzero(np.diff(occupied)>1)+1)
    bands=[band for band in bands if len(band)>=5]
    if not bands:return None
    band=bands[0];mask=mask[band[0]:band[-1]+1]
    ys,xs=np.where(mask)
    if not len(xs):return None
    return mask[ys.min():ys.max()+1,xs.min():xs.max()+1].copy(),bounds


def same(a,b):return a.shape==b.shape and np.array_equal(a,b)


def same_control(a,b):
    if same(a,b):return True
    if abs(a.shape[0]-b.shape[0])>1 or abs(a.shape[1]-b.shape[1])>1:return False
    h=max(a.shape[0],b.shape[0])+2;w=max(a.shape[1],b.shape[1])+2
    left=np.zeros((h,w),bool);left[1:1+a.shape[0],1:1+a.shape[1]]=a
    # Compression moves anti-aliased label edges substantially. Commands
    # still require matching word dimensions and one unique learned label.
    limit=min(64,max(3,int(min(a.sum(),b.sum())*.30)))
    for dy in (0,1,2):
        for dx in (0,1,2):
            right=np.zeros((h,w),bool);right[dy:dy+b.shape[0],dx:dx+b.shape[1]]=b
            if np.count_nonzero(left!=right)<=limit:return True
    return False


def same_text_pixels(a,b):
    if a.shape!=b.shape or not a.size:return False
    if np.array_equal(a,b):return True
    left=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);right=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    votes=0
    for threshold in (100,140,180,200,220):
        ink=left<threshold;size=np.count_nonzero(ink)
        # Tiny codec edge changes are bounded to at most three pixels, not
        # a percentage of the whole white rectangle. Header letters A/B
        # must still remain distinct.
        limit=min(3,int(size*.006))
        if size>5 and np.count_nonzero(ink!=(right<threshold))<=limit:votes+=1
    if votes>=2:return True
    # Preserve the strong stroke cores in both directions. Compression can
    # move anti-aliased gray edges without adding a new black stroke; a
    # different A/B label or digit must not gain ink in a definite white hole.
    core_left=left<120;core_right=right<120
    if min(np.count_nonzero(core_left),np.count_nonzero(core_right))<10:return False
    return (not np.any(core_left & (right>=225)) and
            not np.any(core_right & (left>=225)))


def load(flow):
    cached=getattr(flow,'visual_profile_library',None)
    if cached is not None:return cached
    try:
        raw=json.loads(PATH.read_text(encoding='utf-8'))
        profiles=[{'threshold':p.get('threshold',180),'atlas':{c:[np.asarray(t,dtype=bool) for t in ts] for c,ts in p['atlas'].items()},
                   'controls':[(np.asarray(t,dtype=bool),c) for t,c in p['controls']]} for p in raw['profiles']]
    except (OSError,ValueError,KeyError):profiles=[]
    try:
        native=json.loads((PATH.parent/'native_player_controls.json').read_text(encoding='utf-8'))
        profiles.append({'threshold':180,'atlas':{},'controls':[(np.asarray(t,dtype=bool),c) for t,c in native['controls']]})
    except (OSError,ValueError,KeyError):pass
    flow.visual_profile_library=profiles
    return profiles


def compatible(profiles,letters,parts,*,threshold=180):
    if len(set(letters)&set('0123456789'))<2:return []
    from player_clock_templates import decode_tile
    return [p for p in profiles if p.get('threshold',180)==threshold and
            ''.join(decode_tile(tile,p['atlas']) or '?' for tile in parts)==letters]


def identify_control(profiles,image,anchor):
    item=button_mask(image,anchor)
    if item is None:return None
    mask,box=item
    def play_prefix(tile):
        columns=np.flatnonzero(tile.any(axis=0))
        gaps=[(a,b) for a,b in zip(columns,columns[1:]) if b-a>=3 and a>=tile.shape[1]*.5 and tile.shape[1]-b<=tile.shape[1]*.4]
        return tile[:,:gaps[-1][0]+1] if len(gaps)==1 else tile
    labels={label for p in profiles for tile,label in p['controls']
            if same_control(mask,tile) or label=='play' and same_control(play_prefix(mask),play_prefix(tile))}
    if len(labels)!=1:return None
    label=labels.pop()
    return ('play '+anchor['name'].lower() if label=='play' else label),box


def remember_control(flow,image,player):
    item=button_mask(image,player)
    if item is None:return
    mask,_=item;label='play' if player['control'].startswith('play ') else player['control']
    known=getattr(flow,'player_control_templates',[])
    if not any(c==label and same(mask,t) for t,c in known):known.append((mask,label))
    flow.player_control_templates=known[-32:]
