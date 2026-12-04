"""Local screenshot-only recognition for the sample TTS evaluation layout."""
from dataclasses import dataclass
import re
import hashlib
import time
import cv2
import numpy as np
from pathlib import Path


@dataclass
class Target:
    name: str
    label: tuple
    button: tuple
    state: str
    confidence: float


def frame_bgr(frame):
    w, h, rgb = frame
    return cv2.cvtColor(np.frombuffer(rgb, np.uint8).reshape(h, w, 3), cv2.COLOR_RGB2BGR)


def glyph_state(image, box):
    x, y, w, h = box
    crop = image[y:y+h, x:x+w]
    if crop.size == 0: return 'unknown'
    # At 12-18 px a pause bar may be only one pixel wide: contour area
    # would be zero. Normalize before contour extraction, without inventing ink.
    crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_NEAREST)
    w = h = 64
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    yy, xx = np.ogrid[:h, :w]
    inner = ((xx-(w-1)/2)/(w*.34))**2 + ((yy-(h-1)/2)/(h*.34))**2 < 1
    for threshold in (180, 150, 120):
        mask = ((gray > threshold) & inner).astype(np.uint8)*255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pieces = [c for c in contours if cv2.contourArea(c) > max(1, w*h*.009)]
        if len(pieces) == 2:
            rects = sorted([cv2.boundingRect(c) for c in pieces])
            if (all(r[3] > r[2]*1.4 for r in rects)
                    and abs(rects[0][1]-rects[1][1]) < h*.12
                    and abs(rects[0][3]-rects[1][3]) < h*.15):
                return 'active'
            # A remote cursor's small white outline can overlap the play
            # icon. It is not a second pause bar. Admit the dominant central
            # triangle only when the extra piece is substantially smaller.
            dominant=sorted(pieces,key=cv2.contourArea,reverse=True)
            if cv2.contourArea(dominant[1])<cv2.contourArea(dominant[0])*.5:
                a,b,cw,ch=cv2.boundingRect(dominant[0])
                if abs(a+cw/2-w/2)<w*.15:pieces=[dominant[0]]
        if len(pieces) == 1:
            c = pieces[0]
            a, b, cw, ch = cv2.boundingRect(c)
            if cw < w*.2 or ch < h*.25: continue
            # A right-pointing triangle has much more ink in its left half.
            region = mask[b:b+ch, a:a+cw]
            left = np.count_nonzero(region[:, :max(1, cw//2)])
            right = np.count_nonzero(region[:, cw//2:])
            polygon = cv2.approxPolyDP(c, cv2.arcLength(c, True)*.07, True)
            if 3 <= len(polygon) <= 5 and left > right*1.25:
                return 'idle'
    return 'unknown'


def player_buttons(image, threshold=85):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (gray < threshold).astype(np.uint8)*255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL if threshold == 85 else cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if not (12 <= w <= 80 and 12 <= h <= 80 and .78 < w/h < 1.28): continue
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        if area/(w*h) < .55 or perimeter == 0 or 4*np.pi*area/perimeter**2 < .6: continue
        state = glyph_state(image, (x, y, w, h))
        if state != 'unknown': result.append(((x, y, w, h), state))
    return result


def prerequisite_name(text, require_heading=False):
    """Exact player/prerequisite identity; one OCR edit only in 'first'."""
    text=re.sub(r'[^a-z0-9]','',text.lower())
    for name,heading,action in (('A',r'a?responsea',r'playinputs?'),
                                ('B',r'b?responseb',r'playresponsea')):
        prefix=heading+r'\d{0,2}'
        if not require_heading:prefix='(?:'+prefix+')?'
        match=re.fullmatch(prefix+action+r'([a-z]{4,6})',text)
        if not match:continue
        word=match[1];expected='first'
        if len(word)==5:
            close=sum(a!=b for a,b in zip(word,expected))<=1
        elif len(word)==4:
            close=any(expected[:i]+expected[i+1:]==word for i in range(5))
        else:
            close=any(word[:i]+word[i+1:]==expected for i in range(6))
        if close:return name
    return None


def label_name(text):
    # A lock icon between the response heading and its prerequisite can be
    # recognized as 8/0. Admit only that bounded, exact header structure;
    # numbered quick-replay labels and digits elsewhere remain excluded.
    locked_name=prerequisite_name(text,require_heading=True)
    if locked_name:return locked_name
    # Numbered quick-replay controls are not player section headers.
    if re.search(r'\d', text): return None
    text = re.sub(r'[^a-z]', '', text.lower())
    if text in ('responseaplayinputfirst', 'responseaplayinputsfirst', 'aresponseaplayinputfirst', 'aresponseaplayinputsfirst'): return 'A'
    if text in ('responsebplayresponseafirst', 'bresponsebplayresponseafirst'): return 'B'
    if text in ('responsea', 'aresponsea'): return 'A'
    if text in ('responseb', 'bresponseb'): return 'B'
    if text in ('inputspeech', 'inputspeechvoice', 'generatespeechusingthisvoice', 'inputaudio'):
        return 'Input'
    # Restrict typo tolerance to the long reference heading; never fuzzy-match
    # A vs B. Small remote text commonly reads this/voice as thls/voloe.
    reference = 'generatespeechusingthisvoice'
    if abs(len(text)-len(reference)) <= 3:
        costs = list(range(len(reference)+1))
        for i, char in enumerate(text, 1):
            updated = [i]
            for j, other in enumerate(reference, 1):
                updated.append(min(updated[-1]+1, costs[j]+1, costs[j-1]+(char != other)))
            costs = updated
        if costs[-1] <= 3: return 'Input'
    return None


def isolated_response_title(text):
    # Exact observed word confusions only. Never fuzzy-match the A/B letter
    # or accept numbered quick-replay controls as player titles.
    match=re.fullmatch(r'(?:(A|B)\s+)?(?:Response|Rosponse|Reponse)\s+(A|B)(?:\s+[eo08])?',text.strip(),re.I)
    if not match:return None
    prefix,name=match.groups();name=name.upper()
    return name if prefix is None or prefix.upper()==name else None


def disabled_player_surface(image,button):
    x,y,w,h=button
    right=min(image.shape[1],x+round(image.shape[1]*.38))
    control=image[max(0,y):y+h,max(0,x):x+w]
    wave=image[max(0,y-h*3):max(0,y-h),max(0,x):right]
    hint=image[max(0,y-h*5):max(0,y-h*2),max(0,x+w):right]
    if not control.size or not wave.size or not hint.size:return False
    pale=np.median(cv2.cvtColor(control,cv2.COLOR_BGR2GRAY))>80
    faded=float(np.mean(cv2.cvtColor(wave,cv2.COLOR_BGR2GRAY)<90))<.005
    hsv=cv2.cvtColor(hint,cv2.COLOR_BGR2HSV)
    gold=np.count_nonzero((hsv[:,:,0]>=10)&(hsv[:,:,0]<=45)&(hsv[:,:,1]>=25)&(hsv[:,:,2]>100))
    return bool(pale and faded and gold>=12)


def associate(lines, buttons, shape):
    """Only bind header labels to the left-hand control of a player below it."""
    height, width = shape[:2]
    labels = []
    container_labels=set()
    for quad, text, confidence in lines:
        name = label_name(text)
        # Some reference tasks label the container only "Inputs". Bind it
        # only to a real player above BOTH response headings; a text-only
        # Inputs container must never manufacture a reference player.
        if not name and re.sub(r'[^a-z]','',text.lower())=='inputs':
            response_tops=[float(np.asarray(q)[:,1].min()) for q,t,s in lines
                           if label_name(t) in ('A','B') and s>=.85]
            if len(response_tops)>=2:
                q=np.asarray(quad)
                candidates=[b for b,_ in buttons if q[:,1].max()<b[1] and
                            b[1]+b[3]<min(response_tops) and
                            abs(b[0]-q[:,0].min())<max(30,(q[:,1].max()-q[:,1].min())*4)]
                if len(candidates)==1:name='Input'
        if not name or confidence < .85: continue
        q = np.asarray(quad)
        x, y = q.min(axis=0); right, bottom = q.max(axis=0)
        labels.append((name, (int(x), int(y), int(right-x), int(bottom-y)), float(confidence)))
        if name=='Input' and re.sub(r'[^a-z]','',text.lower())=='inputs':
            container_labels.add(labels[-1][1])
    candidates = {n: [] for n in ('Input', 'A', 'B')}
    for name, label, confidence in labels:
        lx, ly, lw, lh = label
        # Response labels in rating rows have no full player below them;
        # quick replay labels are explicitly excluded by label_name.
        for button, state in buttons:
            bx, by, bw, bh = button
            dy = by + bh/2 - (ly + lh)
            dx = bx + bw/2 - lx
            if not (lh*2 < dy < min(height*.42, lh*20)): continue
            # Inputs is a small container label with an icon on its left.
            # Its real player can be indented farther than three text heights.
            # The unique player above both response headings was checked above.
            max_dx=max(lh*3,bw*2) if label in container_labels else lh*3
            if not (-lh*4 < dx < max_dx): continue
            # Another header on the same column between label and control
            # makes ownership ambiguous. Do not cross it.
            crossed = any(other[1][1] > ly + lh and other[1][1] < by
                          and abs(other[1][0]-lx) < max(lw, lh*5)
                          for other in labels if other[1] != label)
            if not crossed: candidates[name].append(Target(name, label, button, state, confidence))
    targets, issues = {}, []
    for name, found in candidates.items():
        if len(found) == 1: targets[name] = found[0]
        else: issues.append(f'{name}: ' + ('未找到完整标签与播放图标' if not found else '存在多个对应，拒绝定位'))
    # Different labels must never own the same button.
    for a in list(targets):
        if any(a != b and targets[a].button == targets[b].button for b in targets):
            issues.append('标签指向同一按钮，拒绝点击')
            return {}, issues
    return targets, issues


class Detector:
    def __init__(self,ocr=None):
        from isolated_ocr import shared_ocr
        model=Path(__file__).resolve().parent/'audio_lab'/'models'/'english-ocr'/'en_PP-OCRv4_rec_mobile.onnx'
        options={'rec_model_path':str(model)} if model.exists() else {}
        self.ocr = shared_ocr() if ocr is None else ocr
        self.english_page_ocr=bool(options)
        if options:self.text_ocr=self.ocr
        self.fast_search=True
        self.fast_ui_ocr=True
        self.focused_form_ocr=True
        self.fast_transition_players=True
        from player_structure_memory import load
        self.player_layouts=load()

    def ui_lines(self,image,max_aspect=42):
        from screen_ocr import ui_text_lines
        # Exact pixels only: never reuse text across a changed timer/page.
        import hashlib
        key=(max_aspect,image.shape,image.dtype.str,hashlib.blake2b(image.tobytes(),digest_size=16).digest())
        cache=getattr(self,'ui_line_cache',{})
        if key in cache:return cache[key]
        lines=ui_text_lines(self.ocr,image,max_aspect=max_aspect)
        if len(cache)>=getattr(self,'ui_cache_size',8):cache.pop(next(iter(cache)),None)
        cache[key]=lines;self.ui_line_cache=cache
        return lines

    def rating_lines(self,image):
        from screen_ocr import ui_text_lines
        from contextlib import nullcontext
        # Rating labels/options are short. Explanatory paragraphs do not
        # determine click targets and need not enter the recognition batch.
        with getattr(self,'recognition_wait',nullcontext)():
            return ui_text_lines(self.ocr,image,max_aspect=24)

    def include_locked(self,image,lines,targets,issues):
        gray_targets,_=associate(lines,player_buttons(image,threshold=170),image.shape)
        for name in ('A','B'):
            target=targets.get(name) or gray_targets.get(name)
            if target is None:continue
            lx,ly,lw,lh=target.label
            locked=any(prerequisite_name(text)==name
                       and abs(float(np.asarray(q)[:,1].min())-ly)<max(12,lh*1.5)
                       and lx-lh*2<=float(np.asarray(q)[:,0].min())<=lx+image.shape[1]*.25
                       and score>=.8 for q,text,score in lines)
            bx,by,bw,bh=target.button
            control=image[max(0,by):by+bh,max(0,bx):bx+bw]
            pale=bool(control.size and np.median(cv2.cvtColor(control,cv2.COLOR_BGR2GRAY))>80)
            if (locked or disabled_player_surface(image,target.button)) and target.state!='active' and pale:
                from dataclasses import replace
                targets[name]=replace(target,state='locked')
        return targets,[issue for issue in issues if issue.split(':')[0] not in targets]

    def response_heading_lines(self,image):
        """Read tiny locked headings beside freshly located paired controls."""
        controls=player_buttons(image,threshold=170)
        pairs=[(a,b) for a,_ in controls for b,_ in controls
               if a[0]<image.shape[1]*.5<b[0]
               and a[1]>image.shape[0]*.2
               and b[0]-a[0]>image.shape[1]*.12
               and abs(a[1]-b[1])<=max(a[3],b[3])
               and min(a[2],b[2])>=max(a[2],b[2])*.7]
        if len(pairs)!=1:return []
        output=[]
        for name,(x,y,w,h) in zip(('A','B'),pairs[0]):
            # Decode the short title first. The larger neighborhood may
            # contain a long transcript above the controls.
            for offset in (5.5,5.8):
                a=max(0,round(x+w*.25));c=min(image.shape[1],round(x+w*3.8))
                b=max(0,round(y-offset*h));d=min(image.shape[0],b+h)
                title=image[b:d,a:c]
                if not title.size:continue
                rows,_=self.ocr(cv2.resize(title,None,fx=4,fy=4),use_det=False,use_cls=False)
                valid=[(text,score) for text,score in rows or [] if score>=.85 and isolated_response_title(text)==name]
                if valid:
                    output.append((np.array([[a,b],[c,b],[c,d],[a,d]]),'Response '+name,valid[0][1]))
                    break
            if any(label_name(text)==name for _,text,_ in output):continue
            left=max(0,x-w);right=min(image.shape[1],x+round(image.shape[1]*.38))
            top=max(0,y-h*9);bottom=max(top+1,y-h*3)
            crop=image[top:bottom,left:right]
            lines=self.ui_lines(cv2.resize(crop,None,fx=2,fy=2))
            # Keep the prerequisite beside its heading; include_locked still
            # requires this explicit text plus an actual pale player control.
            for q,text,score in lines:
                if label_name(text)==name or prerequisite_name(text)==name:
                    output.append((np.asarray(q)/2+[left,top],text,score))
            if not any(label_name(text)==name and score>=.85 for _,text,score in output):
                for offset in (5.5,5.8):
                    a=max(0,round(x+w*.7));c=min(image.shape[1],round(x+w*4.8))
                    b=max(0,round(y-offset*h));d=min(image.shape[0],b+h)
                    title=image[b:d,a:c]
                    if not title.size:continue
                    rows,_=self.ocr(cv2.resize(title,None,fx=4,fy=4),use_det=False,use_cls=False)
                    valid=[(text,score) for text,score in rows or [] if score>=.85 and isolated_response_title(text)==name]
                    if valid:
                        q=np.array([[a,b],[c,b],[c,d],[a,d]])
                        output.append((q,'Response '+name,valid[0][1]))
                        break
        return output

    def question_marker_lines(self,image):
        from rating_reader import question_marker
        height,width=image.shape[:2]
        left=round(width*.62)
        crop=image[:round(height*.55),left:]
        lines=[(np.asarray(q)+[left,0],text,score) for q,text,score in self.ui_lines(crop)]
        known=dict(question_marker(lines))
        if not {'prompt','run'}<=known.keys() or any(len(value)<5 for value in known.values()):
            enlarged=cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
            retry=[(np.asarray(q)/2+[left,0],text,score) for q,text,score in self.ui_lines(enlarged)]
            def completeness(items):
                marker=dict(question_marker(items))
                return len(marker),sum(len(value) for value in marker.values())
            if completeness(retry)>completeness(lines):lines=retry
        # The original audio form places its badge at the LEFT of the page.
        # Conversation layouts use the right side, so search the remaining
        # header only when that fast region has no complete identity.
        known=dict(question_marker(lines))
        if not {'prompt','run'}<=known.keys() or any(len(value)<5 for value in known.values()):
            crop=image[:round(height*.55),:left]
            for scale in (1,2):
                source=crop if scale==1 else cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
                retry=[(np.asarray(q)/scale,text,score) for q,text,score in self.ui_lines(source)]
                observed=dict(question_marker(retry))
                # Keep weak left-hand badges for the dedicated crop reader.
                # Previously they were thrown away unless already complete,
                # so recovery kept searching only the empty right header.
                if any(re.search(r'\b(?:pr[a-z0-9]{2,6}|frompt)\s*#?\s*\d{5,}',t,re.I)
                       for _,t,s in retry if s>=.75):
                    lines=retry
                if {'prompt','run'}<=observed.keys() and all(len(value)>=5 for value in observed.values()):
                    lines=retry
                    break
        # OCR can split "Prompt", "#10773376" and "Run #25450" into
        # separate boxes. Filtering each box by the parsed ID discards the
        # first two, although parsing the complete header succeeds.
        confirmed=self.marker_consensus(image,lines)
        if confirmed is None:
            confirmed=self.compact_marker_consensus(image,lines)
        if confirmed is None and not ({'prompt','run'}<=dict(question_marker(lines)).keys()):
            confirmed=self.partial_marker_consensus(image,lines)
        if confirmed is None:
            confirmed=self.badge_digit_consensus(image,lines)
        return confirmed if confirmed is not None else lines

    def badge_digit_consensus(self,image,lines):
        """Verify both hashtag fields when a tiny badge's labels merge."""
        if not callable(getattr(self,'ocr',None)):return None
        anchors=[q for q,text,score in lines if score>=.8 and re.fullmatch(
            r'\s*(?:frompt|pr[a-z]{2,6})\s*#\d{5,}\s*[·.-]?\s*(?:bur|ru[nm])\s*#\d{5,}\s*',text,re.I)]
        if len(anchors)!=1:return None
        q=np.asarray(anchors[0]);x,y=q.min(axis=0);right,bottom=q.max(axis=0)
        w=right-x;h=bottom-y
        if not 100<w<image.shape[1]*.3 or not 8<=h<=35:return None
        markers=[]
        for name,left,stop in (('prompt',.30,.625),('run',.80,1.01)):
            crop=image[max(0,round(y+2)):min(image.shape[0],round(bottom-2)),
                max(0,round(x+w*left)):min(image.shape[1],round(x+w*stop))]
            if not crop.size:return None
            votes=[]
            for scale in (3,4,5):
                result,_=self.ocr(cv2.resize(crop,None,fx=scale,fy=scale,
                    interpolation=cv2.INTER_CUBIC),use_det=False,use_cls=False)
                values=[re.fullmatch(r'#(\d{5,12})',t.strip()) for t,s in result or [] if s>=.95]
                values=[m[1] for m in values if m]
                if len(values)!=1:return None
                votes.append(values[0])
            if len(set(votes))!=1:return None
            markers.append((name,votes[0]))
        self.last_marker_consensus=True
        text=f'Prompt #{markers[0][1]} Run #{markers[1][1]}'
        return [(anchors[0],text,1.)]

    def partial_marker_consensus(self,image,lines):
        """Recover a faint badge when page OCR retains only one damaged label.

        The weak label only locates a crop. Both literal identifiers must be
        independently read identically at two scales before accepting it.
        """
        from rating_reader import question_marker
        anchors=[np.asarray(q) for q,text,score in lines if score>=.75 and
                re.search(r'\b(?:pr[a-z0-9]{0,6}|frompt|ru[nms])\s*#?\s*\d{5,}',text,re.I)]
        for anchor in anchors:
            x,y=anchor.min(axis=0);right,bottom=anchor.max(axis=0)
            margin=max(240,round(image.shape[1]*.18))
            left=max(0,int(x)-margin);top=max(0,int(y)-24)
            stop=min(image.shape[1],int(right)+margin)
            end=min(image.shape[0],int(bottom)+24)
            crop=image[top:end,left:stop]
            if not crop.size:continue
            votes=[];readings=[]
            for scale in (3,4):
                local=[(np.asarray(q)/scale+[left,top],text,score)
                       for q,text,score in self.ui_lines(cv2.resize(
                           crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR))]
                marker=question_marker(local)
                if (len(marker)==2 and set(dict(marker))=={'prompt','run'}
                        and all(len(value)>=5 for _,value in marker)):
                    votes.append(marker);readings=local
            if len(votes)==2 and votes[0]==votes[1]:
                self.last_marker_consensus=True
                return readings
        return None

    def compact_marker_consensus(self,image,lines):
        """Read the two fields separately when a tiny badge merges them."""
        from rating_reader import question_marker
        anchors=[q for q,text,score in lines if score>=.75 and
                 re.search(r'\b(?:pr[a-z0-9]{3,5}|frompt)\s*#?\s*\d{5,}\s*[·-]?\s*(?:ru[nm]|bur)(?=\s|#|\d|$)',text,re.I)]
        if len(anchors)!=1:return None
        x,y=np.floor(np.asarray(anchors[0]).min(axis=0)).astype(int)
        right,bottom=np.ceil(np.asarray(anchors[0]).max(axis=0)).astype(int)
        if not (0<=x<right<=image.shape[1] and 0<=y<bottom<=image.shape[0]):return None
        y=max(0,y-2)
        bottom=min(image.shape[0],bottom+2)
        gray=cv2.cvtColor(image[y:bottom,x:min(image.shape[1],right+2)],cv2.COLOR_BGR2GRAY)
        ink=gray<205
        columns=np.flatnonzero(ink.any(axis=0))
        # The centered separator dot is isolated by whitespace on both sides.
        groups=np.split(columns,np.flatnonzero(np.diff(columns)>1)+1)
        separators=[int(group[0]) for previous,group,following in zip(groups,groups[1:],groups[2:])
                    if group.size<=2 and .48*gray.shape[1]<group[0]<.73*gray.shape[1]
                    and group[0]-previous[-1]>=5 and following[0]-group[-1]>=5]
        if len(separators)!=1:return None
        split=separators[0]
        run_start=int(columns[columns>split+1][0])-2
        gaps=[int(b) for a,b in zip(columns,columns[1:])
              if b-a>=6 and .06*gray.shape[1]<b<.17*gray.shape[1]]
        start=gaps[0]-4 if len(gaps)==1 else 0
        rows=np.flatnonzero(ink.any(axis=1))
        top=max(0,int(rows[0])-3);end=min(gray.shape[0],int(rows[-1])+2)
        marker=[]
        for name,left,stop in (('prompt',start,split-3),('run',run_start,gray.shape[1])):
            crop=gray[top:end,left:stop]
            votes=[]
            # Accept the observed label confusion only after locating the
            # separator and independently cropping the two fields.
            label=r'pr(?:ompt|omt|amt)[ _]*#?' if name=='prompt' else r'ru[nm][ _]*#?'
            for scale,method in ((3,cv2.INTER_CUBIC),(4,cv2.INTER_LINEAR),
                                 (5,cv2.INTER_CUBIC),(6,cv2.INTER_CUBIC)):
                enlarged=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=method)
                normalized=cv2.normalize(enlarged,None,0,255,cv2.NORM_MINMAX)
                padded=cv2.copyMakeBorder(normalized,8,8,8,8,cv2.BORDER_CONSTANT,value=255)
                decoded,_=self.ocr(padded,use_det=False,use_cls=False)
                for text,score in decoded or []:
                    match=re.fullmatch(label+r'\s*(\d{5,})',text.strip(),re.I)
                    if score>=.85 and match:
                        votes.append(match[1])
            if len(votes)<2 or len(set(votes))!=1:return None
            marker.append((name,votes[0]))
        self.last_marker_consensus=True
        text=f'Prompt #{marker[0][1]} Run #{marker[1][1]}'
        return [entry for entry in lines if not question_marker([entry])]+[(anchors[0],text,1.)]

    def marker_consensus(self,image,lines):
        """Literal full-header recognition at three scales, no digit repair."""
        from rating_reader import question_marker
        self.last_marker_consensus=False
        if not callable(getattr(self,'ocr',None)):return None
        anchors=[q for q,text,score in lines if score>=.75 and question_marker([(q,text,score)])]
        if not anchors:return None
        points=np.concatenate([np.asarray(q) for q in anchors])
        a,b=np.floor(points.min(axis=0)).astype(int);c,d=np.ceil(points.max(axis=0)).astype(int)
        a,b=max(0,a-6),max(0,b-6);c,d=min(image.shape[1],c+6),min(image.shape[0],d+6)
        crop=image[b:d,a:c]
        if not crop.size:return None
        votes=[]
        scales=(2,3,4)
        decoded=None
        recognize=getattr(self.ocr,'text_rec',None)
        if callable(recognize):
            batch=recognize([cv2.resize(crop,None,fx=scale,fy=scale) for scale in scales])
            if (isinstance(batch,tuple) and len(batch)==2 and isinstance(batch[0],(list,tuple))
                    and len(batch[0])==len(scales)):
                decoded=[([row],batch[1]) for row in batch[0]]
        for index,scale in enumerate(scales):
            result=decoded[index] if decoded is not None else self.ocr(
                cv2.resize(crop,None,fx=scale,fy=scale),use_det=False,use_cls=False)
            if not isinstance(result,tuple) or len(result)!=2:return None
            for text,score in result[0] or []:
                if score<.9:continue
                marker=question_marker([(np.zeros((4,2)),text,score)])
                if set(dict(marker))=={'prompt','run'} and all(len(v)>=5 for _,v in marker):
                    votes.append((scale,marker));break
        if len(votes)<2 or len({m for _,m in votes})!=1:return None
        quad=np.array([[a,b],[c,b],[c,d],[a,d]])
        marker=votes[0][1]
        text='Prompt #'+dict(marker)['prompt']+' Run #'+dict(marker)['run']
        self.last_marker_consensus=True
        return [entry for entry in lines if not question_marker([entry])]+[(quad,text,1.)]

    def transition_players(self,image,*,fallback=True):
        # The changed header is verified separately. For the submission
        # boundary, read A/B titles beside newly detected physical controls;
        # transcript and timer OCR are unnecessary until recording begins.
        lines=self.response_heading_lines(image)
        targets,issues=associate(lines,player_buttons(image,threshold=170),image.shape)
        targets,issues=self.include_locked(image,lines,targets,issues)
        if {'A','B'}<=targets.keys():return targets,issues,0.
        if not fallback:return targets,issues,0.
        return self.detect(image)

    def read_question_marker(self,image,*,fresh=False):
        from rating_reader import question_marker
        if not getattr(self,'marker_text_boxes',None):
            contours,_=cv2.findContours(cv2.Canny(image,8,30),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            badges=sorted(set(cv2.boundingRect(c) for c in contours if
                image.shape[0]*.13<cv2.boundingRect(c)[1]<image.shape[0]*.32
                and image.shape[1]*.12<cv2.boundingRect(c)[0]<image.shape[1]*.5
                and 150<cv2.boundingRect(c)[2]<image.shape[1]*.26
                and 18<=cv2.boundingRect(c)[3]<=40))
            # Multiple edge contours of one real badge are one region.
            if badges and all(max(abs(a-b) for a,b in zip(box,badges[0]))<=4 for box in badges):
                x,y,w,h=max(badges,key=lambda b:b[2]*b[3])
                self.marker_text_boxes=[(x+2,y+1,x+w-1,y+h-1)]
                self.marker_region=(image.shape,x,y,x+w,y+h)
        # A compressed badge can lose the letters in Prompt while retaining
        # both hashtag-delimited numeric fields. Re-read its remembered region
        # at independent scales; never restart player discovery for that.
        region=getattr(self,'marker_region',None)
        if region and region[0]==image.shape:
            votes=[];proof=None
            for a,b,c,d in getattr(self,'marker_text_boxes',[]):
                crop=image[b:d,a:c]
                if not crop.size:continue
                for scale in (2,3,4):
                    values,_=self.ocr(cv2.resize(crop,None,fx=scale,fy=scale),use_det=False,use_cls=False)
                    for text,score in values or []:
                        match=re.fullmatch(r'\s*(?:prompt|pompt|pmpt)\s*#\s*(\d{5,12})\s*[·.-]?\s*run\s*#\s*(\d{5,12})\s*',text,re.I)
                        if score>=.8 and match:
                            votes.append((('prompt',match[1]),('run',match[2])))
                            proof=np.array([[a,b],[c,b],[c,d],[a,d]])
                if len(votes)>=2 and len(set(votes))==1:
                    result=votes[0]
                    self.last_marker_consensus=True
                    self.last_marker_lines=[(proof,f'Prompt #{result[0][1]} Run #{result[1][1]}',1.)]
                    self.marker_confirmed_anchor=(image.shape,self.last_marker_lines)
                    return result
        if fresh:
            anchor=getattr(self,'marker_confirmed_anchor',None)
            if isinstance(anchor,tuple) and anchor[0]==image.shape:
                # Fresh means fresh digits, not a full-page search. The crop
                # is reused, but both identifiers need new multi-scale votes.
                confirmed=self.marker_consensus(image,anchor[1])
                if isinstance(confirmed,(tuple,list)):
                    marker=question_marker(confirmed)
                    if {'prompt','run'}<=dict(marker).keys() and all(len(v)>=5 for _,v in marker):
                        self.last_marker_lines=confirmed
                        return marker
            lines=self.question_marker_lines(image)
            self.last_marker_lines=lines
            if getattr(self,'last_marker_consensus',False):
                self.marker_confirmed_anchor=(image.shape,[entry for entry in lines if question_marker([entry])])
            return question_marker(lines)
        region=getattr(self,'marker_region',None)
        if not fresh and region and region[0]==image.shape and hasattr(self,'ocr'):
            fast=[]
            for x,y,right,bottom in getattr(self,'marker_text_boxes',[]):
                crop=image[y:bottom,x:right]
                if not crop.size:break
                result=self.ocr(cv2.resize(crop,None,fx=2,fy=2),use_det=False,use_cls=False)
                if not isinstance(result,tuple) or len(result)!=2:break
                for text,score in result[0] or []:
                    if score>=.9:
                        fast.append((np.array([[x,y],[right,y],[right,bottom],[x,bottom]]),text,score))
            marker=question_marker(fast)
            if {'prompt','run'}<=dict(marker).keys() and all(len(value)>=5 for _,value in marker):
                self.last_marker_lines=fast
                return marker
        if region and region[0]==image.shape:
            _,x,y,right,bottom=region
            crop=image[y:bottom,x:right]
            local=[(np.asarray(q)+[x,y],text,score) for q,text,score in self.ui_lines(crop)]
            marker=question_marker(local)
            if {'prompt','run'}<=dict(marker).keys() and all(len(value)>=5 for _,value in marker):
                self.last_marker_lines=local
                return marker
        lines=self.question_marker_lines(image)
        self.last_marker_lines=lines
        marker=question_marker(lines)
        if lines and {'prompt','run'}<=dict(marker).keys():
            points=np.concatenate([np.asarray(q) for q,_,_ in lines])
            left,top=points.min(axis=0);right,bottom=points.max(axis=0)
            # Room for different ID widths; a missing field falls back to the
            # complete header reader rather than inheriting the previous ID.
            self.marker_region=(image.shape,max(0,int(left)-48),max(0,int(top)-16),
                min(image.shape[1],int(right)+96),min(image.shape[0],int(bottom)+16))
            self.marker_text_boxes=[]
            for q,_,_ in lines:
                a,b=np.asarray(q).min(axis=0);c,d=np.asarray(q).max(axis=0)
                self.marker_text_boxes.append((max(0,int(a)-3),max(0,int(b)-3),
                    min(image.shape[1],int(c)+32),min(image.shape[0],int(d)+3)))
        return marker

    def refine_marker_lines(self,image,lines):
        """Read tiny task IDs from original pixels, not the reduced page."""
        from rating_reader import question_marker
        def complete(current):
            known=dict(question_marker(current))
            if {'prompt','run'}<=known.keys() and all(len(value)>=5 for value in known.values()):return current
            # Both field labels can be corrupted in the reduced page, leaving
            # no exact anchor for the normal crop. Use the same independently
            # localized native header read as the fast identity check.
            header=self.question_marker_lines(image)
            observed=dict(question_marker(header))
            if (known.keys()<observed.keys() or
                    known.keys()<=observed.keys() and all(len(v)>=5 for v in observed.values())
                    and any(len(v)<5 for v in known.values())):
                return [entry for entry in current if not question_marker([entry])]+header
            return current
        labels=[np.asarray(q) for q,text,score in lines
                if question_marker([(q,text,score)]) or
                re.search(r'^(?:Prompt\b|Run(?:\s*#?\s*\d+)?\s*$)',text.strip(),re.I)]
        if not labels:return complete(lines)
        label_points=np.concatenate(labels)
        top,bottom=label_points[:,1].min(),label_points[:,1].max()
        left=label_points[:,0].min()
        indices={i for i,(q,text,score) in enumerate(lines)
                 if abs(float(np.asarray(q)[:,1].mean())-(top+bottom)/2)<=max(12,bottom-top)
                 and float(np.asarray(q)[:,0].min())>=left-12}
        anchors=[entry for i,entry in enumerate(lines) if i in indices]
        points=np.concatenate([np.asarray(q) for q,_,_ in anchors])
        # A reduced-page pass may retain only Run or misread "Prompt" as
        # "Pzompt". Include its neighboring field in the native pixel retry.
        x=max(0,int(points[:,0].min())-max(12,round((bottom-top)*12)));y=max(0,int(points[:,1].min())-8)
        right=min(image.shape[1],int(points[:,0].max())+12)
        bottom=min(image.shape[0],int(points[:,1].max())+8)
        crop=image[y:bottom,x:right]
        if not crop.size:return complete(lines)
        refined=[(np.asarray(q)/2+np.array([x,y]),text,score)
                 for q,text,score in self.ui_lines(cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))]
        before,after=dict(question_marker(anchors)),dict(question_marker(refined))
        if not after or not before.keys()<=after.keys():return complete(lines)
        return complete([entry for i,entry in enumerate(lines) if i not in indices]+refined)

    def detect(self, image):
        from contextlib import nullcontext
        with getattr(self,'recognition_wait',nullcontext)():
            targets,issues,seconds=self._detect(image)
            anchor=getattr(self,'search_input_anchor',None)
            if 'Input' not in targets and isinstance(anchor,dict):
                target=relocate_reference(image,anchor)
                if target is not None:
                    targets['Input']=target
                    issues=[issue for issue in issues if not issue.startswith('Input:')]
            return targets,issues,seconds

    def _detect(self, image):
        start = time.perf_counter()
        if getattr(self,'fast_search',False) is True:
            local=self.regional_players(image)
            if local is not None:
                self.last_structure_path='verified_memory'
                targets,lines=local
                self.last_task_lines=lines
                self.last_input_plain_text=bool('Input' in targets and any(
                    re.sub(r'[^a-z]','',text.lower())=='inputs' and
                    abs(float(np.asarray(q)[:,1].min())-targets['Input'].label[1])<3 for q,text,_ in lines))
                return targets,[],time.perf_counter()-start
        # DEC02_DUAL_STARTUP_FAST_PATH
        from dual_rating_startup import read as dual_rating_startup
        dual=dual_rating_startup(self,image)
        if dual is not None:
            targets,lines=dual
            self.last_task_lines=lines
            self.last_structure_path='dual_rating_native_labels'
            return targets,[],time.perf_counter()-start
        from reference_delivery import short_player_view
        quick=short_player_view(self,image)
        if quick is not None:
            targets,lines=quick
            self.last_task_lines=lines
            self.last_structure_path='five_level_short_labels'
            return targets,[],time.perf_counter()-start
        self.last_structure_path='full_scan'
        scale = min(1, 1280/image.shape[1], 900/image.shape[0])
        reduced = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
        # Player headings are short. Long transcript lines are read later by
        # the task-context reader; they do not locate a play button.
        lines = self.ui_lines(reduced,max_aspect=16)
        lines = [(np.asarray(q)/scale, text, score) for q, text, score in (lines or [])]
        buttons = player_buttons(image)
        targets, issues = associate(lines, buttons, image.shape)
        # Pale, explicitly locked players are already located. Their color is
        # not evidence of a missing label requiring another whole-page pass.
        targets,issues=self.include_locked(image,lines,targets,issues)
        if not {'A','B'}<=targets.keys():
            refined=self.response_heading_lines(image)
            if refined:
                # A single enlarged heading replaces its reduced duplicate.
                names={label_name(text) for _,text,_ in refined}-{None}
                lines=[entry for entry in lines if label_name(entry[1]) not in names]+refined
                targets,issues=associate(lines,buttons,image.shape)
                targets,issues=self.include_locked(image,lines,targets,issues)
        # Downscaling can erase one otherwise visible response heading. Retry
        # at native resolution before reporting that its player is absent.
        if scale < 1 and not {'A', 'B'} <= targets.keys():
            native = self.ui_lines(image)
            if native:
                lines = native
                targets, issues = associate(lines, buttons, image.shape)
                targets,issues=self.include_locked(image,lines,targets,issues)
        # Reference headings are much smaller than A/B headings on this page.
        # Retry only the upper content area at higher resolution, not the whole
        # desktop. Preserve coordinates in the original screenshot.
        positive_ab=(classify_task(targets,lines,image.shape)[0]==('A','B')
            and len(player_buttons(image,threshold=170))==2)
        if (not positive_ab and {'A','B'}<=targets.keys() and 'Input' not in targets
                and any('elo' in text.lower() for _,text,score in lines if score>=.8)):
            # Short-label OCR intentionally skips the long no-transcript
            # notice. Read that bounded input panel before costly searches
            # for a reference player that this task explicitly does not have.
            boundary=min(targets[n].label[1] for n in ('A','B'))
            left=max(0,min(targets[n].label[0] for n in ('A','B'))-60)
            top=max(0,round(image.shape[0]*.16))
            panel=image[top:boundary,left:]
            if panel.size:
                notice=self.ui_lines(panel,max_aspect=120)
                lines.extend((np.asarray(q)+[left,top],text,score) for q,text,score in notice
                             if 'transcript' in text.lower() and score>=.8)
                positive_ab=(classify_task(targets,lines,image.shape)[0]==('A','B')
                    and len(player_buttons(image,threshold=170))==2)
        if 'Input' not in targets and not positive_ab:
            boundary = min((t.label[1] for n, t in targets.items() if n in ('A', 'B')),
                           default=int(image.shape[0]*.6))
            # Read the text column above an actual reference control without
            # its adjacent person icon. This also works while both responses
            # are locked and avoids whole-panel OCR retries at the page top.
            controls=[box for box,_ in buttons if len(box)==4 and box[1]+box[3]<boundary]
            if len(controls)==1 and {'A','B'}<=targets.keys():
                bx,by,bw,bh=controls[0]
                x=max(0,round(bx-bw*.4));right=min(image.shape[1],x+max(180,bw*7))
                local=image[:by,x:right]
                headings=self.ui_lines(local)
                reference=[(np.asarray(q)+[x,0],text,score) for q,text,score in headings
                           if re.sub(r'[^a-z]','',text.lower())=='inputs' and score>=.9]
                if reference:
                    combined=[item for item in lines if label_name(item[1])!='Input'
                              and re.sub(r'[^a-z]','',item[1].lower())!='inputs']+reference
                    found,missing=associate(combined,buttons,image.shape)
                    if 'Input' in found:
                        lines=combined
                        targets['Input']=found['Input']
                        issues=[issue for issue in issues if not issue.startswith('Input:')]
        if 'Input' not in targets and not positive_ab:
            boundary = min((t.label[1] for n, t in targets.items() if n in ('A', 'B')),
                           default=int(image.shape[0]*.6))
            anchor = targets.get('A')
            left = max(0, anchor.label[0]-anchor.label[3]*8) if anchor else 0
            right = min(image.shape[1], left+int(image.shape[1]*.62))
            upper = image[:max(1, boundary), left:right]
            # Tiny reference headings need the full recognizer's normal path.
            # This fallback is limited to the upper crop, not another page OCR.
            extra,_ = self.ocr(cv2.resize(upper, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),use_cls=False)
            retry = [(np.asarray(q)/2+np.array([left, 0]), text, score) for q, text, score in (extra or [])
                     if label_name(text) == 'Input' or re.sub(r'[^a-z]','',text.lower())=='inputs']
            # Replace an existing uncertain Input anchor rather than duplicate it.
            if retry:
                combined = [item for item in lines if label_name(item[1]) != 'Input'
                            and re.sub(r'[^a-z]','',item[1].lower())!='inputs'] + retry
                lines = combined
                targets, issues = associate(combined, buttons, image.shape)
            if 'Input' not in targets:
                # Enlarging the whole upper panel can merge the person icon
                # into "10Inputs". Re-detect the short container heading at
                # native resolution, preserving the independent player checks.
                native=self.ui_lines(upper)
                reference=[(np.asarray(q)+[left,0],text,score) for q,text,score in native
                           if label_name(text)=='Input' or re.sub(r'[^a-z]','',text.lower())=='inputs']
                if reference:
                    lines=[item for item in lines if label_name(item[1])!='Input'
                           and re.sub(r'[^a-z]','',item[1].lower())!='inputs']+reference
                    targets,issues=associate(lines,buttons,image.shape)
                if 'Input' not in targets:
                    # A person icon immediately before Inputs is sometimes
                    # decoded as a/o/10. Verify the text without that icon;
                    # never accept the corrupted token as a heading directly.
                    for q,text,score in native:
                        if not re.fullmatch(r'(?:a|o|10)inputs',re.sub(r'[^a-z0-9]','',text.lower())):continue
                        points=np.asarray(q);a,b=points.min(axis=0);c,d=points.max(axis=0)
                        a=max(0,int(a+min((d-b), (c-a)*.28)));b=max(0,int(b)-3)
                        c=min(upper.shape[1],int(c)+5);d=min(upper.shape[0],int(d)+3)
                        crop=upper[b:d,a:c]
                        if not crop.size:continue
                        decoded,_=self.ocr(cv2.resize(crop,None,fx=3,fy=3),use_det=False,use_cls=False)
                        scores=[s for t,s in decoded or [] if t.strip().lower()=='inputs' and s>=.9]
                        if not scores:continue
                        box=np.array([[a,b],[c,b],[c,d],[a,d]])+[left,0]
                        verified=(box,'Inputs',max(scores))
                        lines=[item for item in lines if label_name(item[1])!='Input'
                               and re.sub(r'[^a-z]','',item[1].lower())!='inputs']+[verified]
                        targets,issues=associate(lines,buttons,image.shape)
                        if 'Input' in targets:break
        # Locked players are lighter and can include an unlock instruction in
        # the heading. Admit their geometry only with an explicit nearby lock
        # instruction, and mark them locked rather than clickable idle.
        targets,issues=self.include_locked(image,lines,targets,issues)
        if 'Input' not in targets:
            # The reference button can turn blue on hover, putting its gray
            # value above the dark-button threshold. Require the same header,
            # circular control and readable play/pause glyph at the lighter
            # threshold; never infer a player from text alone.
            lighter,_=associate(lines,player_buttons(image,threshold=170),image.shape)
            if 'Input' in lighter:
                targets['Input']=lighter['Input']
                issues=[issue for issue in issues if not issue.startswith('Input:')]
        # Marker refinement is done by the dedicated identity reader when
        # needed. Do not decode the same header again during every location.
        from rating_reader import question_marker
        known_marker=dict(question_marker(lines))
        if not {'prompt','run'}<=known_marker.keys() or any(len(value)<5 for value in known_marker.values()):
            lines=self.refine_marker_lines(image,lines)
        confirmed=self.marker_consensus(image,lines)
        if confirmed is not None:lines=confirmed
        self.last_task_lines=lines
        self.last_input_plain_text=bool('Input' in targets and any(
            re.sub(r'[^a-z]','',text.lower())=='inputs' and
            abs(float(np.asarray(q)[:,1].min())-targets['Input'].label[1])<3 for q,text,_ in lines))
        if classify_task(targets,lines,image.shape)[0]:
            cues=[entry for entry in lines if re.sub(r'[^a-z]','',entry[1].lower()) in
                ('omnittselo','ttseloevaluation','inputs') or
                'notranscriptisshown' in re.sub(r'[^a-z]','',entry[1].lower())]
            layouts=getattr(self,'player_layouts',[])
            headings={}
            for name,target in targets.items():
                x,y,w,h=target.label
                proof=[entry for entry in lines if abs(float(np.asarray(entry[0])[:,1].min())-y)<max(12,h*1.5)
                    and (label_name(entry[1])==name or prerequisite_name(entry[1])==name or
                         name=='Input' and re.sub('[^a-z]','',entry[1].lower())=='inputs')]
                if not proof:continue
                points=np.concatenate([np.asarray(q) for q,_,_ in proof])
                left,top=np.floor(points.min(axis=0)).astype(int);right,bottom=np.ceil(points.max(axis=0)).astype(int)
                box=(max(0,left-3),max(0,top-3),min(image.shape[1],right+3),min(image.shape[0],bottom+3))
                a,b,c,d=box
                headings[name]={'box':box,'hash':hashlib.blake2b(image[b:d,a:c].tobytes(),digest_size=16).digest(),'lines':proof}
            cue_hashes={}
            for index,(q,_,_) in enumerate(cues):
                x,y=np.floor(np.asarray(q).min(axis=0)).astype(int)
                right,bottom=np.ceil(np.asarray(q).max(axis=0)).astype(int)
                crop=image[max(0,y-2):bottom+2,max(0,x-2):right+2]
                cue_hashes[str(index)]=hashlib.blake2b(crop.tobytes(),digest_size=16).hexdigest()
            marker_boxes=[]
            for q,text,score in lines:
                if score>=.85 and question_marker([(q,text,score)]):
                    x,y=np.floor(np.asarray(q).min(axis=0)).astype(int)
                    right,bottom=np.ceil(np.asarray(q).max(axis=0)).astype(int)
                    marker_boxes.append([max(0,x-3),max(0,y-3),min(image.shape[1],right+3),min(image.shape[0],bottom+3)])
            self.player_layouts=([{'shape':image.shape,'targets':dict(targets),'cues':cues,'headings':headings,'cue_hashes':cue_hashes,'marker_boxes':marker_boxes}]+layouts)[:4]
            from player_structure_memory import save
            save(self.player_layouts)
        return targets, issues, time.perf_counter()-start

    def regional_players(self,image):
        """Read fresh control neighborhoods, never reuse a previous click point."""
        layouts=getattr(self,'player_layouts',[])
        if not layouts:return None
        buttons=player_buttons(image,threshold=170)
        largest=max((box[2] for box,_ in buttons),default=0)
        # Tiny toolbar icons can resemble triangles. Exclude only small
        # controls in the page header; retain every candidate in the body.
        buttons=[(box,state) for box,state in buttons if box[2]>=largest*.85 or box[1]>=image.shape[0]*.2]
        if len(buttons) not in (2,3):return None
        from dataclasses import replace
        for layout in layouts:
            if layout['shape']!=image.shape or len(layout['targets'])!=len(buttons):continue
            # The browser's top position shifts the whole task by a few
            # dozen pixels. Match the complete current control pattern first,
            # then verify labels at translated positions instead of rescanning.
            offsets=[]
            for box,_ in buttons:
                first=next(iter(layout['targets'].values())).button
                dx,dy=box[0]-first[0],box[1]-first[1]
                if abs(dx)>8 or abs(dy)>image.shape[0]*.3:continue
                if all(sum(max(abs(a-b) for a,b in zip(candidate,
                        (target.button[0]+dx,target.button[1]+dy,*target.button[2:])))<=4
                        for candidate,_ in buttons)==1 for target in layout['targets'].values()):
                    offsets.append((dx,dy))
            if len(offsets)!=1:continue
            dx,dy=offsets[0]
            if dx or dy:
                import copy
                layout=copy.deepcopy(layout)
                layout['targets']={name:replace(t,label=(t.label[0]+dx,t.label[1]+dy,*t.label[2:]),
                    button=(t.button[0]+dx,t.button[1]+dy,*t.button[2:])) for name,t in layout['targets'].items()}
                for proof in layout.get('headings',{}).values():
                    a,b,c,d=proof['box'];proof['box']=(a+dx,b+dy,c+dx,d+dy)
                    proof['lines']=[(np.asarray(q)+[dx,dy],t,s) for q,t,s in proof['lines']]
                layout['cues']=[(np.asarray(q)+([dx,dy] if np.asarray(q)[:,1].min()>image.shape[0]*.12 else [0,0]),t,s)
                                for q,t,s in layout['cues']]
                layout['marker_boxes']=[[a+dx,b+dy,c+dx,d+dy] for a,b,c,d in layout.get('marker_boxes',[])]
            matched={}
            for name,target in layout['targets'].items():
                found=[item for item in buttons if max(abs(a-b) for a,b in zip(item[0],target.button))<=4]
                if len(found)!=1:break
                matched[name]=found[0]
            if len(matched)!=len(buttons) or len({box for box,_ in matched.values()})!=len(buttons):continue
            marker_boxes=layout.get('marker_boxes',[])
            if marker_boxes:
                self.marker_text_boxes=marker_boxes
                self.marker_region=(image.shape,min(b[0] for b in marker_boxes),
                    min(b[1] for b in marker_boxes),max(b[2] for b in marker_boxes),max(b[3] for b in marker_boxes))
            marker=self.read_question_marker(image)
            if not {'prompt','run'}<=dict(marker).keys():return None
            targets={};lines=[]
            for name,old in layout['targets'].items():
                proof=layout.get('headings',{}).get(name)
                if proof:
                    a,b,c,d=proof['box']
                    identical=hashlib.blake2b(image[b:d,a:c].tobytes(),digest_size=16).digest()==proof['hash']
                    if identical:
                        box,state=matched[name];bx,by,bw,bh=box
                        pale=np.median(cv2.cvtColor(image[by:by+bh,bx:bx+bw],cv2.COLOR_BGR2GRAY))>80
                        if state=='idle' and pale:
                            if not any(prerequisite_name(text)==name for _,text,_ in proof['lines']):break
                            state='locked'
                        targets[name]=replace(old,button=box,state=state)
                        lines.extend(proof['lines'])
                        continue
                x,y,w,h=old.label;right=min(image.shape[1],x+w+3)
                crop=image[max(0,y-2):y+h+2,max(0,x-2):right]
                rows,_=self.ocr(cv2.resize(crop,None,fx=2,fy=2),use_det=False,use_cls=False)
                valid=[(text,score) for text,score in rows or [] if score>=.85 and
                    (label_name(text)==name or name=='Input' and re.sub('[^a-z]','',text.lower())=='inputs')]
                if len(valid)!=1:break
                text,score=valid[0];box,state=matched[name]
                bx,by,bw,bh=box
                pale=np.median(cv2.cvtColor(image[by:by+bh,bx:bx+bw],cv2.COLOR_BGR2GRAY))>80
                if state=='idle' and pale:
                    if prerequisite_name(text,require_heading=True)!=name and not disabled_player_surface(image,box):break
                    state='locked'
                targets[name]=replace(old,button=box,state=state,confidence=score)
                q=np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
                lines.append((q,text,score))
            if len(targets)!=len(buttons):continue
            for index,(q,old_text,old_score) in enumerate(layout['cues']):
                x,y=np.floor(np.asarray(q).min(axis=0)).astype(int)
                right,bottom=np.ceil(np.asarray(q).max(axis=0)).astype(int)
                crop=image[max(0,y-2):bottom+2,max(0,x-2):right+2]
                if not crop.size:continue
                if layout.get('cue_hashes',{}).get(str(index))==hashlib.blake2b(crop.tobytes(),digest_size=16).hexdigest():
                    lines.append((q,old_text,old_score));continue
                rows,_=self.ocr(cv2.resize(crop,None,fx=2,fy=2),use_det=False,use_cls=False)
                for text,score in rows or []:
                    if score>=.85:lines.append((q,text,score))
            if not classify_task(targets,lines,image.shape)[0]:continue
            lines.extend(getattr(self,'last_marker_lines',[]))
            return targets,lines
        return None


def stable_target(first, second, tolerance=5):
    return first.name == second.name and first.state == second.state and all(
        abs(a-b) <= tolerance for a, b in zip(first.button + first.label, second.button + second.label))


def classify_task(targets, lines, shape):
    """Recognize AB-only from positive page evidence, never a missing Input alone."""
    if {'Input','A','B'} <= targets.keys():
        return ('Input','A','B'), ['已确认三个音频播放器']
    if not {'A','B'} <= targets.keys(): return None, ['A/B 播放器尚未完整确认']
    texts=[re.sub(r'[^a-z]','',text.lower()) for _,text,score in lines if score>=.8]
    if any(label_name(text)=='Input' or 'playinput' in text for text in texts):
        return None, ['页面含参考音频提示，继续寻找 Input']
    a,b=targets['A'],targets['B']
    if a.state=='locked': return None, ['A 尚锁定，不能排除需要先播放 Input']
    side_by_side=(abs(a.label[1]-b.label[1])<=max(a.label[3],b.label[3])*2 and
                  b.label[0]-a.label[0]>shape[1]*.12)
    from reference_delivery import task_profile,NATURALNESS,SCENE
    if side_by_side and task_profile(lines) in (NATURALNESS,SCENE):
        return ('A','B'),['已核验单项五档表单和并排 A/B','本题无参考音频；题型按实际评分标签区分']
    # DEC02_DUAL_FORM_CLASSIFICATION
    dual={'naturalness','overallpreference'}<=set(texts)
    if side_by_side and dual and any('omnittselo' in t or 'ttseloevaluation' in t for t in texts):
        return ('A','B'),['并排 A/B 播放器','已核验 Naturalness 与 Overall Preference 双项表单','未发现参考音频提示']
    elo=any('omnittselo' in text or 'ttseloevaluation' in text for text in texts)
    inputs=any(text=='inputs' for text in texts)
    transcript=any('hereisthetranscript' in text or 'youshouldadjustthespeaking' in text for text in texts)
    audio_only=any('notranscriptisshown' in text and 'comparison' in text for text in texts)
    if side_by_side and ((elo and (inputs or transcript or audio_only)) or (inputs and transcript)):
        return ('A','B'), ['并排 A/B 播放器','已确认 ELO/Inputs/正文提示结构','未发现参考音频或先播放 Input 提示']
    return None, ['尚无足够页面证据确认两段题']


def locate_players(detector, snapshot, mouse, status, required=('Input','A','B'),recover_media=None):
    """Find the audio area, including responses below a long transcript."""
    previous = None
    previous_down = False
    downward_steps = 0
    stationary = 0
    ab_confirmations=0
    seeking_responses=False
    detector.last_search_profile=[]
    detector.search_input_anchor=None
    for attempt in range(31):
        began=time.monotonic()
        image = snapshot()
        # At the bottom of the form no player controls exist. A cheap glyph
        # probe avoids two full-page OCR retries on every upward scroll.
        probe=player_buttons(image) or player_buttons(image,threshold=170) if getattr(detector,'fast_search',False) is True else None
        clipped=bool(probe and max(box[1] for box,_ in probe)<image.shape[0]*.28)
        if getattr(detector,'fast_search',False) is True and stationary==0 and (not probe or clipped):
            targets,issues,seconds={},['尚未看到播放器控件'],0
            detector.last_task_lines=[]
        else:
            targets, issues, seconds = detector.detect(image)
        mouse.check()
        if 'Input' in targets and detector.search_input_anchor is None:
            detector.search_input_anchor=reference_anchor(image,targets['Input'])
            if detector.search_input_anchor is not None:
                from rating_reader import question_marker
                detector.search_input_anchor['marker']=question_marker(getattr(detector,'last_task_lines',[]))
                detector.search_input_anchor['source_image']=image.copy()
        if 'Input' in targets and not {'A','B'}<=targets.keys():seeking_responses=True
        detector.last_search_profile.append({'attempt':attempt,'seconds':round(time.monotonic()-began,3),
                                             'players':list(targets),'ocr_seconds':round(seconds,3),
                                             'structure_path':str(getattr(detector,'last_structure_path','unknown'))})
        if required is None:
            order,evidence=classify_task(targets,getattr(detector,'last_task_lines',[]),image.shape)
            if seeking_responses and order==('A','B'):
                order=None;evidence=['已在上方看到参考播放器，不能将滚动后的 A/B 误判为无参考题']
            ab_confirmations=ab_confirmations+1 if order==('A','B') else 0
            if order==('Input','A','B') or ab_confirmations>=2:
                detector.last_mode_evidence=evidence
                return image,targets,issues,seconds
            if order==('A','B'):
                status('已发现仅 A/B 题型证据，正在再次核对。')
                mouse.wait(.2)
                verified=snapshot()
                # A second unchanged frame confirms the same complete OCR
                # evidence. Any changed page goes through fresh OCR next time.
                if scene_difference(image,verified)<.15 and all(
                        glyph_state(verified,target.button)==target.state for target in targets.values()):
                    detector.last_mode_evidence=evidence
                    return verified,targets,issues,seconds
                continue
        elif set(required) <= targets.keys():
            return image, targets, issues, seconds
        if recover_media and recover_media(image):
            previous=None;stationary=0;downward_steps=0;ab_confirmations=0;seeking_responses=False
            continue
        # A long transcript can push A/B controls below the viewport even
        # while Input is fully visible. Scrolling up then gets stuck at the
        # page top. Move down in small steps while Input still anchors this
        # frame; never merge coordinates from different scroll positions.
        down = ('Input' in targets or seeking_responses) and not {'A','B'} <= targets.keys()
        if down != previous_down:
            previous = None
            stationary = 0
        if previous is not None:
            stationary = stationary+1 if scene_difference(previous, image) < .5 else 0
        if stationary >= 2 or attempt == 30 or (down and downward_steps >= 20):
            reason = ('连续'+('下滚' if down else '上滚')+'后画面不再移动，可能已到页面边缘或滚轮未生效'
                      if stationary >= 2 else '未能在同一画面确认全部播放器，请缩小远程页面显示比例'
                      if down and downward_steps >= 20 else '达到音频区搜索上限')
            return image, targets, issues+[reason], seconds
        missing = '/'.join(n for n in (required or ('Input','A','B')) if n not in targets)
        status(f'正在向'+('下' if down else '上')+f'寻找音频区（{attempt+1}/30），尚未确认 {missing}；找到后自动开始。')
        previous = image.copy()
        previous_down = down
        downward_steps += int(down)
        # Smaller steps near any known player avoid scrolling past its header.
        notches=12 if not targets and getattr(detector,'fast_search',False) is True else 6 if required is None and {'A','B'}<=targets.keys() else 3 if not targets else 1
        mouse.scroll(image.shape, down=down,notches=1 if down else notches)
    return image,{},issues+['题型连续核对不足，没有确认播放器'],seconds


def scene_difference(first, second):
    if first.shape != second.shape: return float('inf')
    a = cv2.resize(first, (320, 180)).astype(np.float32)
    b = cv2.resize(second, (320, 180)).astype(np.float32)
    return float(np.abs(a-b).mean())


def reference_anchor(image,target):
    """Retain visible waveform pixels when a long body scrolls its heading away."""
    x,y,w,h=target.button
    left=max(0,x);top=max(0,y-round(h*2.8))
    right=min(image.shape[1],x+round(w*10));bottom=y-max(3,round(h*.5))
    patch=image[top:bottom,left:right]
    if patch.shape[0]<h or patch.shape[1]<w*5 or float(patch.std())<15:return None
    cy=y+h+max(5,round(h*.3));cb=min(image.shape[0],cy+round(h*2.5))
    cr=min(image.shape[1],round(image.shape[1]*.92))
    context=image[cy:cb,left:cr]
    return {'pixels':patch.copy(),'offset':(x-left,y-top,w,h),'shape':image.shape,
            'context':context.copy(),'context_offset':(cy-top,cr-left)}


def relocate_reference(image,anchor):
    # Match actual current pixels and a fresh circular control. Never combine
    # player coordinates from two scroll positions or bind to body prose.
    if image.shape!=anchor['shape']:return None
    patch=anchor['pixels'];dx,dy,w,h=anchor['offset']
    score=cv2.matchTemplate(image,patch,cv2.TM_CCOEFF_NORMED)
    _,peak,_,point=cv2.minMaxLoc(score)
    if peak<.96:return None
    x,y=point
    suppressed=score.copy()
    suppressed[max(0,y-patch.shape[0]):y+patch.shape[0],max(0,x-patch.shape[1]):x+patch.shape[1]]=-1
    if suppressed.max()>=.92:return None
    context=anchor['context'];cy,width=anchor['context_offset'];cy+=y
    current=image[cy:cy+context.shape[0],x:x+width]
    if (current.shape!=context.shape or not current.size or float(context.std())<10
            or scene_difference(context,current)>2):return None
    box=(x+dx,y+dy,w,h)
    if box[1]+h>image.shape[0]*.96 or box[1]<image.shape[0]*.12:return None
    buttons=player_buttons(image)+player_buttons(image,threshold=170)
    matching=[(b,state) for b,state in buttons if all(abs(a-c)<=4 for a,c in zip(b,box))]
    if not matching:return None
    button,state=min(matching,key=lambda item:sum(abs(a-b) for a,b in zip(item[0],box)))
    if state not in ('idle','active'):return None
    # This visible waveform becomes the static page-check anchor; the old
    # clipped heading is never represented by an off-screen rectangle.
    bx,by,bw,bh=button
    label=(bx,max(round(image.shape[0]*.12),by-round(bh*4)),round(bw*5),max(8,round(bh*.6)))
    return Target('Input',label,button,state,float(peak))


def annotate(image, targets):
    result = image.copy()
    for name, target in targets.items():
        for box, color in ((target.label, (0, 200, 0)), (target.button, (0, 165, 255))):
            x, y, w, h = box
            cv2.rectangle(result, (x, y), (x+w, y+h), color, 2)
        x, y, _, _ = target.button
        cv2.putText(result, f'{name}: {target.state}', (x, max(15, y-8)), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 100, 220), 2)
    return result
