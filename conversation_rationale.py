"""Conditional overall-preference explanation, from this recording's evidence."""
import json,re
import cv2
import numpy as np
from difflib import SequenceMatcher
import hashlib
from rating_reader import judgment_name,is_overall_rationale_heading


class RationaleBlocked(RuntimeError):
    """Preserve the field; retrying the whole task cannot repair its contents."""


class PreferenceReviewBlocked(RationaleBlocked):
    """No reliable choice exists yet; this is not a missing-text problem."""


def review_signature(folder):
    from pathlib import Path
    hashes=[]
    for name in ('user_rationale.json','agent_online_review.json','overall_delivery_review.json','five_field_review.json'):
        path=Path(folder)/name
        try:hashes.append((name,hashlib.sha256(path.read_bytes()).hexdigest()))
        except FileNotFoundError:pass
    return hashlib.sha256(json.dumps(hashes).encode()).hexdigest() if hashes else None


def new_bound_review(folder,identity,previous_signature,required_any=None):
    from pathlib import Path
    folder=Path(folder)
    if review_signature(folder)==previous_signature:return False
    try:
        result=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
        if dict(json.loads((folder/'identity.json').read_text(encoding='utf-8')))!=dict(identity):return False
        from conversation_comment_writer import listening_review
        review=listening_review(folder,result)
        if review is None:return False
        available={'overall'}|{key for key,value in review.get('criterion_choices',{}).items()
                              if key in ('responsiveness','naturalness') and value in ('A','B','Both Good','Both Bad')}
        return required_any is None or bool(available.intersection(required_any))
    except (OSError,ValueError,TypeError,KeyError):return False


def normalized(text):return re.sub('[^a-z0-9]','',text.lower())


def readback_matches(expected,observed,*,actual_count=None):
    """Exact letters/digits, with narrowly corroborated OCR disambiguation.

    This is NOT used for question IDs, numbers, choices or other field text.
    No inserted/deleted words, changed negation, or numeric aliases are allowed.
    """
    a,b=normalized(expected),normalized(observed)
    if a==b:return True
    if len(a)!=len(b):
        # rn may look like m. The independently displayed complete character
        # count must distinguish two typed letters from a one-letter typo.
        positions=[len(normalized(expected[:match.start()])) for match in re.finditer('rn',expected.lower())]
        return actual_count==len(expected) and len(a)==len(b)+1 and any(
            a[:position]+'m'+a[position+2:]==b for position in positions)
    pronouns={len(normalized(expected[:m.start()])) for m in re.finditer(r'\bI\b',expected)}
    changed=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    return bool(changed) and len(changed)<=2 and all(i in pronouns and a[i]=='i' and b[i]=='1' for i in changed)


def keyboard_safe_comment(text):
    # Double quote is Shift+apostrophe on US but Shift+2 on the remote UK
    # keyboard. Plain apostrophes avoid sending @ through the remote layout.
    return text.replace('"',"'")


def unchanged_field_text(expected,observed):
    # A pixel repaint may be harmless, but changed/empty text is not proof.
    a,b=normalized(expected),normalized(observed)
    if a and a==b:return True
    # Two saved OCR reads of the fixed UI placeholder differ only in I/l and
    # garbled/garbied. This alias NEVER applies to arbitrary user comments.
    template=normalized(OVERALL_PLACEHOLDER)
    def ui_alias(s):return s.replace('lfyouchose','ifyouchose').replace('garbied','garbled')
    return ui_alias(a)==template and ui_alias(b)==template


def preinput_text_frame(reference,fresh,field,*,placeholder=False):
    """Exclude the known pointer target only over a previously blank area.

    The placeholder must still match after OCR; user text never qualifies as
    a placeholder simply because a pointer-sized patch was excluded.
    """
    if not placeholder or reference.shape!=fresh.shape:return fresh
    x,y,w,h=map(int,field)
    left,top,right,bottom=x+w-65,y+h-35,x+w-20,y+h-5
    if min(left,top)<0 or right>reference.shape[1] or bottom>reference.shape[0]:return fresh
    blank=reference[top:bottom,left:right]
    if not blank.size or np.any(cv2.cvtColor(blank,cv2.COLOR_BGR2GRAY)<200):return fresh
    clean=fresh.copy()
    clean[top:bottom,left:right]=blank
    return clean


def plain_evidence(text,winner):
    """Shorten the supplied evidence without adding new listening claims."""
    from rationale_voice import plain_words
    text=plain_words(text)
    text=re.split(r',\s*(?:making\s+it|leading\s+to|resulting\s+in)\b',text.strip(),maxsplit=1,flags=re.I)[0]
    text=re.sub(r'^'+winner+r' has better signal quality\b',winner+' sounds clearer',text,flags=re.I)
    text=re.sub(r'^'+winner+r' has better responsiveness\b',winner+' responds more naturally',text,flags=re.I)
    text=re.sub(r'\bfewer internal speech gaps\b','fewer pauses within sentences',text,flags=re.I)
    text=re.sub(r'\bmore natural flow\b','smoother phrasing',text,flags=re.I)
    text=re.sub(r'\bslightly better signal quality\b','slightly clearer audio',text,flags=re.I)
    text=re.sub(r'^([AB]) sounds clearer,\s*',r'\1 sounds clearer, with ',text)
    text=text.replace('interruptions, and smoother phrasing','interruptions and smoother phrasing')
    text=text.replace('sounds clearer and smoother conversational flow',
                      'sounds clearer, and the conversation flows more smoothly')
    text=text.rstrip(' .;')+'.'
    if len(text)<50:text=text.rstrip('.')+', which makes it easier to follow.'
    return text


def reason(result,answers,*,single_narrator=False):
    item=result['judgments']['overall'];winner=answers['overall']
    evidence=item.get('evidence',[])
    if winner in ('Both Good','Both Bad'):
        judgments=result['judgments']
        if winner=='Both Good':
            if single_narrator and judgments.get('naturalness',{}).get('judgment')=='Both Good':
                text='Both sound natural overall. I do not have a clear preference between them.'
            elif all(judgments.get(k,{}).get('judgment')=='Both Good' for k in ('responsiveness','naturalness')):
                text='Both sound natural and respond well to each other. I do not prefer one over the other.'
            else:text='Both sound good overall. I do not have a clear preference between them.'
        else:
            if judgments.get('naturalness',{}).get('judgment')=='Both Bad':
                text='Neither sounds very natural. I do not prefer one over the other.'
            else:text='Both are poor overall. I do not prefer one over the other.'
        return text
    # This pipeline's first item is canonical AB; the second is BA. The
    # consistent review flag confirms the BA decision after label reversal.
    if (winner not in ('A','B') or item.get('reason')!='consistent_local_evidence_review'
            or not evidence or not isinstance(evidence[0],str)
            or not re.match(r'\b'+winner+r'\b',evidence[0])):
        raise RuntimeError('本题缺少与总体选择一致的文字依据，未编造理由。')
    text=plain_evidence(evidence[0],winner)
    if not 50<=len(text)<=240 or any(not 32<=ord(c)<=126 for c in text):
        raise RuntimeError('本题理由不符合已支持的英文长度，未输入。')
    return text


def localized_reason(folder,result,answers):
    """Locate a measured break in matching passages, without quoting unverified ASR.

    Times refer to saved WAVs, not estimated speaker identities or browser time.
    A pause alone is not a mistake; only use it to illustrate an already supported
    overall preference whose canonical evidence explicitly mentions gaps.
    """
    winner=answers['overall']
    item=result['judgments']['overall']
    if winner not in ('A','B') or item.get('reason')!='consistent_local_evidence_review':return None
    if not re.search(r'\b(?:gaps|pauses|interruptions)\b',' '.join(item.get('evidence',[])[:1]),re.I):return None
    evidence=result.get('acoustic_evidence',{})
    hashes={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in ('A','B')}
    if hashes!=result.get('audio_sha256') or hashes!=evidence.get('audio_sha256'):return None
    context=evidence.get('conversation_context',{})
    loser='B' if winner=='A' else 'A'
    def segments(n):return context.get(n,{}).get('transcription',{}).get('segments',[])
    def longest(n,segment):
        regions=evidence.get('acoustic_observations',{}).get(n,{}).get('speech_activity',{}).get('regions',[])
        # Internal VAD interval only; exclude leading/trailing silence.
        gaps=[(b['start']-a['end'],a['end'],b['start']) for a,b in zip(regions,regions[1:])
              if segment['start']+.3<a['end']<b['start']<segment['end']-.3]
        return max(gaps,default=(0,None,None))
    candidates=[]
    for a in segments(winner):
        if len(normalized(a.get('text','')))<25:continue
        matches=[b for b in segments(loser) if SequenceMatcher(None,normalized(a['text']),normalized(b.get('text','')),autojunk=False).ratio()>=.93]
        if len(matches)!=1:continue
        b=matches[0];good=longest(winner,a);bad=longest(loser,b)
        if bad[0]>=.55 and bad[0]-good[0]>=.35:candidates.append((bad[0]-good[0],a,b,good,bad))
    if not candidates:return None
    _,a,b,good,bad=max(candidates,key=lambda row:row[0])
    def stamp(t):return str(int(t)//60)+':'+str(int(t)%60).zfill(2)
    text=(f"Around {stamp(a['start'])}-{stamp(a['end'])} in the saved A/B audio, {winner} keeps the passage moving. "
          f"{loser} leaves a {bad[0]:.1f}-second break in the matching passage; that tips it toward {winner} for me.")
    (folder/'rationale_local_evidence.json').write_text(json.dumps({'audio_sha256':hashes,
        'text':text,'matching_segments':{winner:a,loser:b},'longest_internal_vad_gap':{winner:good,loser:bad},
        'limits':'ASR locates matching passages only; no verbatim quote, verified turn identity, emotion or pronunciation claim.'},indent=2),encoding='utf-8')
    return text if len(text)<=240 else None


def phrase_reason(folder,result,answers):
    """Describe a specific verified cue; preference still comes from the review."""
    path=folder/'rationale_phrase_review.json';winner=answers['overall']
    if not path.exists() or winner not in ('A','B'):return None
    if result['judgments'].get('naturalness',{}).get('judgment')!=winner:return None
    data=json.loads(path.read_text(encoding='utf-8'))
    hashes={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'}
    if data.get('audio_sha256')!=hashes or hashes!=result.get('audio_sha256'):return None
    for observation in data.get('observations',[]):
        if observation.get('kind')!='question_word_pitch_rise' or observation.get('more_restrained')!=winner:continue
        other='B' if winner=='A' else 'A';phrase=observation['phrase'];word=observation['word'].rstrip('?')
        text=(f'On "{phrase}", {winner} gives "{word}" a gentler lift. '
              f'{other} pushes that ending up more sharply; I prefer {winner} here.')
        if 50<=len(text)<=240 and all(32<=ord(c)<=126 for c in text):return text
    return None


def faint_textarea_boxes(gray,left,bottom,*,max_width=.85):
    fields=[]
    for level in (248,252):
        mask=(gray<level).astype(np.uint8)*255
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x,y,w,h=cv2.boundingRect(contour)
            if not (gray.shape[1]*.2<w<gray.shape[1]*max_width and 35<h<160
                    and abs(x-left)<15 and bottom<y<bottom+65):continue
            ink=gray[y:y+h,x:x+w]<253
            edges=((ink[:4,:],0),(ink[-4:,:],0),(ink[:,:4],1),(ink[:,-4:],1))
            if any(float(np.mean(np.any(edge,axis=axis)))<.8 for edge,axis in edges):continue
            if not any(abs(x-a)<5 and abs(y-b)<5 and abs(w-c)<5 and abs(h-d)<5 for a,b,c,d in fields):
                fields.append((x,y,w,h))
        if fields:break
    return fields


def locate(lines,image,detector=None,*,heading_predicate=is_overall_rationale_heading,max_width=.85):
    from conversation_form import rationale_minimum
    headings=[np.asarray(q) for q,t,s in lines if s>=.8 and heading_predicate(t)]
    if len(headings)!=1:return None
    q=headings[0];left,top=q.min(axis=0);right,bottom=q.max(axis=0)
    nearby=' '.join(t for q,t,s in lines if s>=.75 and abs(np.asarray(q)[:,1].mean()-(top+bottom)/2)<35)
    minimum=rationale_minimum(nearby)
    if minimum is None and detector is not None and hasattr(detector,'rating_lines'):
        # The small full-frame pass can lose the faint minimum while the
        # native rating pass reads it. Require the same current heading.
        native=detector.rating_lines(image)
        same_heading=' '.join(t for nq,t,s in native or [] if s>=.8
            and heading_predicate(t)
            and abs(np.asarray(nq)[:,1].mean()-(top+bottom)/2)<35)
        minimum=rationale_minimum(same_heading)
    if minimum is None and detector is not None:
        lx=max(0,int(left)-5);ly=max(0,int(top)-10)
        rx=min(image.shape[1],lx+round(image.shape[1]*.42));by=min(image.shape[0],int(bottom)+20)
        for scale in (2,3):
            detail=detector.ui_lines(cv2.resize(image[ly:by,lx:rx],None,fx=scale,fy=scale,
                interpolation=cv2.INTER_CUBIC),max_aspect=120)
            text=' '.join(t for q,t,s in detail or [] if s>=.8)
            minimum=rationale_minimum(text)
            if minimum is not None:break
    if minimum!=50:
        raise RuntimeError('总体理由的长度要求未读清，未输入。')
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);fields=[]
    for low,high in ((25,80),(8,24),(3,12)):
        contours,_=cv2.findContours(cv2.Canny(gray,low,high),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x,y,w,h=cv2.boundingRect(c)
            if (image.shape[1]*.2<w<image.shape[1]*max_width and 35<h<160
                    and abs(x-left)<15 and bottom<y<bottom+65):
                duplicate=None
                for i,(a,b,c,d) in enumerate(fields):
                    overlap=max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
                    if overlap/max(1,w*h+c*d-overlap)>.7:duplicate=i;break
                if duplicate is None:fields.append((x,y,w,h))
                elif w*h>fields[duplicate][2]*fields[duplicate][3]:fields[duplicate]=(x,y,w,h)
        if fields:break
    # Pointer/text contours can create multiple Canny candidates inside a
    # pale wide textarea. Resolve only by a complete four-sided faint border.
    if len(fields)!=1:fields=faint_textarea_boxes(gray,left,bottom,max_width=max_width)
    if len(fields)!=1:raise RuntimeError('总体理由输入框未唯一确认，未输入。')
    return fields[0]


def stitch_fragment_reads(reads,expected,*,allow_prefix=False):
    """Join independently read overlapping crops; never fill an unread gap."""
    if len(reads)!=3:return None
    parts=[normalized(text) for text in reads]
    states={parts[0][:-trim] if trim else parts[0] for trim in range(4)}
    for index,part in enumerate(parts[1:],1):
        options={part[left:len(part)-right if right else None]
                 for left in range(4) for right in (range(4) if index==1 else (0,))}
        joined=set()
        for prior in states:
            for text in options:
                for size in range(min(len(prior),len(text)),11,-1):
                    if prior[-size:]==text[:size]:joined.add(prior+text[size:])
        if not joined or len(joined)>256:return None
        states=joined
    full=next((text for text in states if readback_matches(expected,text)),None)
    if full is not None:return full
    target=normalized(expected)
    if allow_prefix:
        return next((text for text in states if len(text)>=50 and target.startswith(text)
                     and 1<=len(target)-len(text)<=3),None)
    return None


def owned_tail_remainder(expected,observed,count):
    if not isinstance(count,int) or not 1<=len(expected)-count<=3 or count<50:return None
    return expected[count:] if readback_matches(expected[:count],observed,actual_count=count) else None


def field_character_count(detector,image,box):
    x,y,w,h=box;crop=image[y+h+1:min(image.shape[0],y+h+45),x:x+min(w,400)]
    if not crop.size:return None
    rows=detector.ui_lines(cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC),max_aspect=120)
    values={int(match.group(1)) for q,text,score in rows or [] if score>=.8
            for match in re.finditer(r'\b(\d{1,3})\s*characters\b',text,re.I)}
    return next(iter(values)) if len(values)==1 else None


def field_text(detector,image,box,*,expected=None):
    x,y,w,h=box;crop=image[y+5:y+h-5,x+6:x+w-6]
    first='';first_lines=[]
    for scale in ((2,3,4) if expected is not None else (2,)):
        lines=detector.ui_lines(cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC),max_aspect=120)
        text=' '.join(t for q,t,s in sorted(lines or [],key=lambda r:(round(np.asarray(r[0])[:,1].mean()/20),np.asarray(r[0])[:,0].min())) if s>=.8)
        if scale==2:first=text;first_lines=[row for row in lines or [] if row[2]>=.8]
        if expected is None or readback_matches(expected,text):return text
    if len(first_lines)==1 and len(normalized(first))>80:
        # Long single lines can hit recognizer width limits. Read three
        # overlapping pixel crops and require exact observed overlap plus
        # complete agreement with the owned text; no edit-distance aliases.
        fragments=[]
        for left,right in ((0,.45),(.275,.725),(.55,1)):
            part=crop[:,round(crop.shape[1]*left):round(crop.shape[1]*right)]
            rows=detector.ui_lines(cv2.resize(part,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC),max_aspect=120)
            rows=[row for row in rows or [] if row[2]>=.8]
            if not rows:break
            centers=[np.asarray(q)[:,1].mean() for q,t,s in rows]
            heights=[np.ptp(np.asarray(q)[:,1]) for q,t,s in rows]
            if max(centers)-min(centers)>max(12,max(heights)*.7):break
            fragments.append(' '.join(t for q,t,s in sorted(rows,key=lambda row:np.asarray(row[0])[:,0].min())))
        stitched=stitch_fragment_reads(fragments,expected,allow_prefix=True)
        if stitched is not None:return stitched
    # Never choose a near match or turn a missing letter into an approval.
    return first


def repair_owned_tail(flow,result,text,field,image):
    """One bounded append after complete prefix and on-page count agree."""
    path=flow.folder/'overall_rationale.json'
    try:prior=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return False
    if (prior.get('state')!='typing' or prior.get('text')!=text or prior.get('tail_repair_attempted')
            or dict(prior.get('identity',()))!=dict(flow.identity)
            or prior.get('audio_sha256')!=result.get('audio_sha256')):return False
    observed=field_text(flow.detector,image,field,expected=text)
    count=field_character_count(flow.detector,image,field)
    suffix=owned_tail_remainder(text,observed,count)
    if suffix is None:return False
    def verify_prefix():
        fresh=flow.grab(flow.hwnd)[0]
        actual=field_text(flow.detector,fresh,field,expected=text)
        actual_count=field_character_count(flow.detector,fresh,field)
        if actual_count!=count or owned_tail_remainder(text,actual,actual_count)!=suffix:
            raise RationaleBlocked('补尾前文字或计数已变化，未输入。')
    x,y,w,h=field
    flow.mouse.click_box((x+w-45,y+h-20,15,6),image.shape,before_press=verify_prefix)
    prior['tail_repair_attempted']=True
    path.write_text(json.dumps(prior,ensure_ascii=False,indent=2),encoding='utf-8')
    (flow.folder/'owned_tail_repair.json').write_text(json.dumps({
        'basis':'same_question_owned_prefix_and_visible_character_count',
        'observed_prefix':observed,'observed_count':count,'suffix':suffix,'identity':flow.identity},
        ensure_ascii=False,indent=2),encoding='utf-8')
    flow.status('已核验本题原文与字符计数，仅补齐末尾遗漏字符，再完整读回。')
    flow.mouse.type_ascii(suffix,append_owned_tail=True)
    flow.mouse.move((image.shape[1]*.95,image.shape[0]*.5),image.shape,quick=True)
    flow.mouse.wait_observation(.5)
    return True


def generate_text(folder,identity,result,answers,lines):
    """Use a bound listening review directly; otherwise require passage cues."""
    from pathlib import Path
    from conversation_comment_writer import generate,listening_review
    folder=Path(folder)
    approved=listening_review(folder,result)
    if not approved or approved['choice']!=answers.get('overall'):
        from audio_lab.conversation_passage_evidence import review as review_passages
        passage_path=folder/'rationale_passage_review.json'
        existing=json.loads(passage_path.read_text(encoding='utf-8')) if passage_path.exists() else {}
        if not existing.get('observations'):
            source=folder/'rationale_transcript_observation.json'
            initial=json.loads(source.read_text(encoding='utf-8')) if source.exists() else {'lines':[]}
            expanded={'identity':identity,'basis':'verified_current_form_frame',
                      'lines':initial.get('lines',[])+[{'text':t,'score':float(s)} for _,t,s in lines or []]}
            (folder/'rationale_transcript_observation_expanded.json').write_text(
                json.dumps(expanded,ensure_ascii=False,indent=2),encoding='utf-8')
            review_passages(folder,result.get('acoustic_evidence',{}))
    return keyboard_safe_comment(generate(folder,result,answers))


OVERALL_PLACEHOLDER = ('Required. In 1-2 sentences, explain what made you prefer the conversation you picked for Overall Preference '
    '(e.g. naturalness, turn-taking and responsiveness, prosody/intonation, pacing, emotion, pronunciation, skipped/garbled or cut-off words). '
    'Do not base it on voice timbre or audio quality. If you chose a tie, explain why both are good or both are bad.')


def verify_clipped_placeholder(detector,image,field,contents):
    """Verify this exact grey UI template locally, never an arbitrary prefix."""
    expected=normalized(OVERALL_PLACEHOLDER);observed=normalized(contents)
    proof={'accepted':False,'initial_read':contents,'field':list(field),'tail_reads':[]}
    if len(observed)<180 or not expected.startswith(observed):return False,proof
    x,y,w,h=map(int,field);crop=image[y+5:y+h-5,x+6:x+w-6]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY);ink=gray[gray<210]
    if not len(ink):return False,proof
    proof['ink_tenth_percentile']=float(np.percentile(ink,10))
    # Actual textarea values are dark. The retained placeholder is grey;
    # the tiny I-beam is not enough to change this text-wide percentile.
    if proof['ink_tenth_percentile']<110:return False,proof
    if observed==expected:
        proof['accepted']=True;return True,proof
    rows=detector.ui_lines(cv2.resize(crop,None,fx=2,fy=2),max_aspect=120)
    tails=[(np.asarray(q)/2,t) for q,t,s in rows if s>=.85 and 'ifyouchose' in normalized(t)]
    if len(tails)!=1:return False,proof
    q,anchor=tails[0];anchor=normalized(anchor)
    if not observed.endswith(anchor):return False,proof
    top=max(0,int(q[:,1].min())-3);bottom=min(crop.shape[0],int(q[:,1].max())+4)
    band=crop[top:bottom];columns=np.flatnonzero((cv2.cvtColor(band,cv2.COLOR_BGR2GRAY)<210).any(axis=0))
    if not len(columns):return False,proof
    band=band[:,max(0,int(columns[0])-3):min(band.shape[1],int(columns[-1])+4)]
    votes=[]
    for scale in (2,3):
        decoded,_=detector.ocr(cv2.resize(band,None,fx=scale,fy=scale),use_det=False,use_cls=False)
        values=[t for t,s in decoded or [] if s>=.9]
        proof['tail_reads'].append(values)
        if len(values)!=1:return False,proof
        tail=normalized(values[0])
        tail=tail.replace('qualitylfyouchose','qualityifyouchose')
        # Observed I-beam occludes only the t in this placeholder's 'a tie'.
        # This alias never applies to user text, answers, IDs or rationale.
        tail=tail.replace('choseaieexplain','choseatieexplain')
        votes.append(observed[:-len(anchor)]+tail==expected)
    proof['accepted']=all(votes)
    return proof['accepted'],proof


def complete(flow,result,answers,image,screen):
    if getattr(flow,'agent_assisted_submit',False) is True:
        from conversation_comment_writer import listening_review
        if listening_review(flow.folder,result) is None:
            raise RationaleBlocked('在线听评尚未确认本题理由，保留已选项并等待同题听评。')
    # Save the verified geometry before reading a newly required text field.
    # A restart must not rediscover already selected white-on-color labels.
    cv2.imwrite(str(flow.folder/'rating_form_cache.png'),image)
    (flow.folder/'rating_form_cache.json').write_text(json.dumps(screen,ensure_ascii=False,
        default=lambda x:np.asarray(x).tolist()),encoding='utf-8')
    path=flow.folder/'overall_rationale.json'
    if screen.get('submit_enabled') and not path.exists():return None
    # Reuse this required field-location pass for the transcript still visible
    # above the form. Initial playback scrolls that transcript independently.
    lines=flow.detector.ui_lines(image,max_aspect=120)
    field=locate(lines,image,flow.detector)
    if field is None:return None
    # No generic/technical fallback. Wording is bound to an actual quoted
    # passage and locked comparative facts from this recording's full analysis.
    try:
        flow.status('正在根据本题录音核实的具体词句写评论，不使用机器指标兜底。')
        from worker_watch import bounded_wait
        with bounded_wait('grounded_comment_generation',130):
            text=generate_text(flow.folder,flow.identity,result,answers,lines)
    except ValueError as exc:raise RationaleBlocked(str(exc)) from exc
    previous=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    if previous is not None:
        if (dict(previous.get('identity',()))!=dict(flow.identity)
                or previous.get('audio_sha256')!=result.get('audio_sha256')):
            raise RationaleBlocked('保存的评论与当前题或录音不一致，未复用。')
    contents=field_text(flow.detector,image,field,expected=previous['text'] if previous else None)
    contents_count=(field_character_count(flow.detector,image,field) if previous
                    and not readback_matches(previous['text'],contents) else None)
    placeholder=(normalized(contents).startswith(('requiredin12sentences','requiredln12sentences'))
                 and normalized(contents).endswith('botharegoodorbotharebad'))
    if contents and not placeholder:
        placeholder,proof=verify_clipped_placeholder(flow.detector,image,field,contents)
        (flow.folder/'rationale_placeholder_check.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    replace_owned=False
    if contents and not placeholder:
        if previous and not readback_matches(previous['text'],contents,actual_count=contents_count) and repair_owned_tail(flow,result,previous['text'],field,image):
            image=flow.grab(flow.hwnd)[0]
            contents=field_text(flow.detector,image,field,expected=previous['text'])
            contents_count=field_character_count(flow.detector,image,field)
            previous=json.loads(path.read_text(encoding='utf-8'))
        if not previous or not readback_matches(previous['text'],contents,actual_count=contents_count):
            raise RationaleBlocked('总体理由已有文字，保留原文，不覆盖；不返回音频区重试。')
        replace_owned=(text!=previous['text'] or not readback_matches(text,contents,actual_count=contents_count))
    if not contents or placeholder or replace_owned:
        if previous and previous.get('state')=='typing' and not replace_owned:
            raise RationaleBlocked('总体理由可能部分输入，保留现场，不重复输入或返回音频区。')
        x,y,w,h=field
        def empty_before_press():
            fresh=flow.grab(flow.hwnd)[0]
            if not np.array_equal(image[y+3:y+h-3,x+3:x+w-3],fresh[y+3:y+h-3,x+3:x+w-3]):
                # The pointer becomes an I-beam over the field. Exclude its
                # blank lower-right target, then compare actual text strokes.
                from player_visual_profiles import same_text_pixels
                a=image[y+5:y+h-5,x+6:x+w-6].copy()
                b=fresh[y+5:y+h-5,x+6:x+w-6].copy()
                a[-35:,-65:]=255;b[-35:,-65:]=255
                if not same_text_pixels(a,b):
                    # Compare the actual field text before treating a hover,
                    # caret or remote compression repaint as an edit. The
                    # original field geometry and ownership remain required.
                    text_frame=preinput_text_frame(image,fresh,field,placeholder=placeholder)
                    observed=field_text(flow.detector,text_frame,field)
                    unchanged=unchanged_field_text(contents,observed)
                    cv2.imwrite(str(flow.folder/'rationale_preinput_reference.png'),image)
                    cv2.imwrite(str(flow.folder/'rationale_preinput_repaint.png'),fresh)
                    (flow.folder/'rationale_preinput_check.json').write_text(json.dumps({
                        'expected':contents,'observed':observed,'same_normalized_text':unchanged,
                        'field':list(field),'identity':flow.identity},ensure_ascii=False,indent=2),encoding='utf-8')
                    if not unchanged:
                        raise RationaleBlocked('理由输入前文字未匹配，保留现场，未输入。')
        try:
            comment=json.loads((flow.folder/'grounded_comment.json').read_text(encoding='utf-8'))
            basis=comment.get('basis','grounded_passage_v1')
        except (OSError,ValueError):basis='grounded_passage_v1'
        data={'state':'planned','text':text,'identity':flow.identity,
            'basis':basis,'evidence_file':str(flow.folder/'grounded_comment.json'),
            'replaces_verified_owned_text':previous['text'] if replace_owned else None,
            'audio_sha256':result.get('audio_sha256',{})}
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        flow.mouse.click_box((x+w-45,y+h-20,15,6),image.shape,before_press=empty_before_press)
        data['state']='typing'
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        flow.status('正在慢速填写本题理由；v2 输入完成后直接衔接提交。' if getattr(flow,'v2_enabled',False) else '正在填写与本题总体选择一致的模型理由，并读回核验。')
        if replace_owned:flow.mouse.type_ascii(text,replace_owned_text=True)
        else:flow.mouse.type_ascii(text)
        if getattr(flow,'v2_enabled',False):
            data['state']='filled_not_read_back'
            path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
            flow.rationale_input_completed=True
            flow.log('rationale_input_completed',characters=len(text),final_ocr_readback=False)
            return flow.grab(flow.hwnd)[0],screen
        flow.mouse.move((image.shape[1]*.95,image.shape[0]*.5),image.shape,quick=True)
        flow.mouse.wait_observation(.5)
    readings=[];counts=[];observed_count=None
    for attempt in range(3):
        fresh=flow.grab(flow.hwnd)[0]
        observed=field_text(flow.detector,fresh,field,expected=text)
        observed_count=field_character_count(flow.detector,fresh,field) if not readback_matches(text,observed) else None
        readings.append(observed)
        counts.append(observed_count)
        if readback_matches(text,observed,actual_count=observed_count):break
        # A remote frame may still contain the final keystroke/caret repaint.
        # Retry observation only; never duplicate or overwrite entered text.
        flow.mouse.wait_observation(.35)
    if not readback_matches(text,observed,actual_count=observed_count) and repair_owned_tail(flow,result,text,field,fresh):
        fresh=flow.grab(flow.hwnd)[0]
        observed=field_text(flow.detector,fresh,field,expected=text)
        observed_count=field_character_count(flow.detector,fresh,field) if not readback_matches(text,observed) else None
        readings.append(observed)
        counts.append(observed_count)
    (flow.folder/'rationale_readback.json').write_text(json.dumps(
        {'expected':text,'observed':readings,'visible_character_counts':counts},ensure_ascii=False,indent=2),encoding='utf-8')
    if not readback_matches(text,observed,actual_count=observed_count):
        cv2.imwrite(str(flow.folder/'rationale_readback_failure.png'),fresh)
        raise RationaleBlocked('总体理由读回未完全匹配，保留文字，不提交或重复输入。')
    from conversation_form import check_bound
    from rating_reader import refresh_selections,submit_enabled
    checked={**screen,'rows':refresh_selections(fresh,screen['rows']),
             'submit_enabled':submit_enabled(fresh,screen['submit_boxes'])}
    # Only our verified text insertion may change; retain the existing
    # geometry and whole-page guard for every other pixel and rating control.
    x,y,w,h=field;reference=image.copy()
    reference[max(0,y-4):y+h+4,max(0,x-4):x+w+4]=fresh[max(0,y-4):y+h+4,max(0,x-4):x+w+4]
    from conversation_form import control_box
    for box in screen['submit_boxes']:
        bx,by,bw,bh=control_box(fresh,box) or box
        reference[max(0,by-4):by+bh+4,max(0,bx-4):bx+bw+4]=fresh[max(0,by-4):by+bh+4,max(0,bx-4):bx+bw+4]
    try:check_bound((reference,screen),fresh,checked)
    except RuntimeError:
        from conversation_form_tracking import after_verified_input
        checked=after_verified_input(image,screen,fresh)
        if checked is None:
            from conversation_form_tracking import after_verified_input_ocr
            checked=after_verified_input_ocr(flow.detector,image,screen,fresh,field)
        if checked is None:
            cv2.imwrite(str(flow.folder/'rationale_state_failure.png'),fresh)
            raise RationaleBlocked('评论已读回，但评分位置变化未核验；保留文字，不重做录音或重复输入。')
    overall=next((r for r in checked['rows'] if r['key']=='overall'),None)
    if not overall or overall['selection_state']!='selected' or judgment_name(overall['selected'])!=answers['overall']:
        raise RuntimeError('理由已填写，但总体选择发生变化，未提交。')
    # Other ratings and the enabled Submit control are checked by the outer
    # submit path. They must not suppress a valid explanation of overall.
    data=json.loads(path.read_text(encoding='utf-8'));data['state']='filled_verified'
    flow.rationale_filled_verified=True
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    cv2.imwrite(str(flow.folder/'overall_rationale_verified.png'),fresh)
    return fresh,checked
