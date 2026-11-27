"""Timer OCR and playback state; no mouse or desktop side effects."""
from dataclasses import dataclass
from collections import Counter
import re
import cv2
import numpy as np
from vision import glyph_state


class PlaybackEvidenceError(RuntimeError):
    """Incomplete playback can be retried, but never counted as complete."""


class CaptureRepairPending(RuntimeError):
    """Keep failed PCM and inspect the same task; never reset its retry budget."""


class PlaybackStalled(PlaybackEvidenceError):
    """An active clock stopped advancing; clicks need fresh response evidence."""


class CaptureRepairFailed(CaptureRepairPending):
    """All preserved attempts failed validation; stop instead of waiting forever."""


class MediaDurationUnavailable(CaptureRepairFailed):
    """The page repeatedly displays a literal zero duration, not an OCR gap."""


class PlaybackStartMissed(CaptureRepairFailed):
    """Terminal clock without observed playback: preserve PCM, never replay."""


def has_zero_duration(detector,name):
    values=getattr(detector,'zero_duration_players',None)
    return isinstance(values,set) and name in values


@dataclass
class Reading:
    state: str
    current: int | None = None
    total: int | None = None


def parse_timer(text):
    normalized = text.replace('O', '0').replace('o', '0').replace('：', ':')
    normalized = re.sub(r'\s+', '', normalized)
    # Compression can make a visible colon read as a period. Retain a real
    # separator on both sides; undelimited digits such as 003 remain invalid.
    match = re.fullmatch(r'(\d{1,2})[:.]([0-5]\d)[/|](\d{1,2})[:.]([0-5]\d)', normalized)
    if not match: return None
    a, b, c, d = map(int, match.groups())
    current, total = a*60+b, c*60+d
    if 0 < total <= 3600 and current <= total: return current, total
    return None


def faded_timer_consensus(detector,image,button):
    """Recover faded punctuation/digits from pixels, never repair OCR text."""
    x,y,w,h=button
    top=max(0,round(y+h*.125));bottom=min(image.shape[0],round(y+h*.90625))
    left=max(0,round(x+w*1.94))
    for extent in (5.28,5.2,5.35):
        crop=image[top:bottom,left:min(image.shape[1],round(x+w*extent))]
        if not crop.size:continue
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        votes=[]
        for threshold in (206,208,210):
            binary=cv2.threshold(gray,threshold,255,cv2.THRESH_BINARY)[1]
            enlarged=cv2.resize(binary,None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST)
            enlarged=cv2.copyMakeBorder(enlarged,10,10,10,10,cv2.BORDER_CONSTANT,value=255)
            rows,_=detector.ocr(enlarged,use_det=False,use_cls=False)
            values={parse_timer(text) for text,score in rows or [] if score>=.85 and parse_timer(text)}
            if len(values)==1:votes.append(values.pop())
        if len(votes)>=2 and len(set(votes))==1:return votes[0]
    return None


def duration_field_consensus(detector,image,button):
    """Read the literal m:ss duration independently of the current time."""
    x,y,w,h=button
    votes=[]
    for left,right,scale in ((3.71,5.32,2),(3.71,5.32,3),(3.71,5.32,4),
                             (3.87,5.23,4),(3.6,5.32,4),(3.75,5.32,4),
                             (3.6,5.0,2),(3.6,5.0,3),(3.6,5.0,4),
                             (3.55,4.8,2),(3.55,4.8,3),(3.55,4.8,4)):
        # Tight vertical bounds remove remote pointer tails and blank margins
        # without changing the literal duration syntax or confidence floor.
        top,bottom=(y+round(h*.2),y+round(h*.73)) if right in (5.0,4.8) else (y,y+h)
        crop=image[max(0,top):min(image.shape[0],bottom),max(0,round(x+w*left)):min(image.shape[1],round(x+w*right))]
        if not crop.size:continue
        enlarged=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
        rows,_=detector.ocr(enlarged,use_det=False,use_cls=False)
        values=set()
        for text,score in rows or []:
            match=re.fullmatch(r'(\d{1,2}):([0-5]\d)',re.sub(r'\s+','',text))
            if score>=.9 and match:
                value=int(match[1])*60+int(match[2])
                if 0<value<=3600:values.add(value)
        if len(values)==1:votes.append(values.pop())
    # A compressed final digit can need cubic resampling within the field.
    # Supplement a single/absent vote; never override existing disagreement.
    if len(votes)<2 and len(set(votes))<=1:
        for left,right in ((3.55,5.1),(3.8,5.2)):
            crop=image[max(0,y+round(h*.125)):min(image.shape[0],y+round(h*.875)),
                       max(0,round(x+w*left)):min(image.shape[1],round(x+w*right))]
            if not crop.size:continue
            rows,_=detector.ocr(cv2.resize(crop,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),use_det=False,use_cls=False)
            values=set()
            for text,score in rows or []:
                match=re.fullmatch(r'(\d{1,2}):([0-5]\d)',re.sub(r'\s+','',text))
                if score>=.9 and match:
                    value=int(match[1])*60+int(match[2])
                    if 0<value<=3600:values.add(value)
            if len(values)>1:return None
            if values:votes.append(values.pop())
    if votes:
        return votes[0] if len(votes)>=2 and len(set(votes))==1 else None
    # Only rescue absent literal votes. Conflicting existing digits stay unknown.
    votes=[]
    for left,right in ((3.55,5.1),(3.71,5.32)):
        crop=image[max(0,y+round(h*.125)):min(image.shape[0],y+round(h*.875)),
                   max(0,round(x+w*left)):min(image.shape[1],round(x+w*right))]
        if not crop.size:continue
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        for threshold in (195,200):
            binary=cv2.threshold(gray,threshold,255,cv2.THRESH_BINARY)[1]
            enlarged=cv2.resize(binary,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
            rows,_=detector.ocr(enlarged,use_det=False,use_cls=False)
            values=set()
            for text,score in rows or []:
                match=re.fullmatch(r'(\d{1,2}):([0-5]\d)',re.sub(r'\s+','',text))
                if score>=.9 and match:
                    value=int(match[1])*60+int(match[2])
                    if 0<value<=3600:values.add(value)
            if len(values)>1:return None
            if values:votes.append(values.pop())
    return votes[0] if len(votes)>=3 and len(set(votes))==1 else None


def zero_current_consensus(detector,image,button):
    x,y,w,h=button
    crop=image[max(0,y):min(image.shape[0],y+h),max(0,round(x+w*2.1)):min(image.shape[1],round(x+w*3.2))]
    if not crop.size:return False
    votes=0
    for scale in (3,4,5):
        rows,_=detector.ocr(cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR),use_det=False,use_cls=False)
        if any(score>=.9 and re.fullmatch(r'0{1,2}:00',re.sub(r'\s+','',text)) for text,score in rows or []):votes+=1
    return votes>=2


def current_field_consensus(detector,image,button):
    """Read literal m:ss from an isolated field; conflicting votes fail closed."""
    x,y,w,h=button
    votes=[]
    for left,right,scale in ((2.1,3.2,3),(2.1,3.2,4),(2.1,3.2,5),
                             (2.2,3.5,3),(2.2,3.5,4),(2.2,3.5,5)):
        crop=image[max(0,y+round(h*.125)):min(image.shape[0],y+round(h*.875)),
                   max(0,round(x+w*left)):min(image.shape[1],round(x+w*right))]
        if not crop.size:continue
        rows,_=detector.ocr(cv2.resize(crop,None,fx=scale,fy=scale),use_det=False,use_cls=False)
        parsed=set()
        for text,score in rows or []:
            match=re.fullmatch(r'(\d{1,2}):([0-5]\d)',re.sub(r'\s+','',text))
            if score>=.9 and match:parsed.add(int(match[1])*60+int(match[2]))
        if len(parsed)==1:votes.append(parsed.pop())
    return votes[0] if len(votes)>=2 and len(set(votes))==1 else None


def compact_timer_consensus(detector,image,button,expected=None):
    """Read the same literal clock in both polling paths.

    Circle bounds include much more vertical padding than the clock text.
    Recognition on the full control height loses faint punctuation, especially
    on short clocks. Two tight resamplings must agree on the complete syntax;
    neither a known duration nor elapsed time supplies missing digits.
    """
    # Exact real glyphs at two ink thresholds are independent of OCR's
    # recurring 8 -> 3/B confusion. Every character must match; no elapsed
    # clock or historical duration supplies a missing digit.
    from elo_timer_glyphs import read as read_glyphs
    literal=read_glyphs(image,button)
    if literal is not None:return literal
    x,y,w,h=button
    votes=[]
    for top,bottom,left in ((.15,.77,2.125),(.25,.8,2),(.3,.7,2)):
        crop=image[max(0,round(y+h*top)):min(image.shape[0],round(y+h*bottom)),
                   max(0,round(x+w*left)):min(image.shape[1],round(x+w*5.2))]
        if not crop.size:continue
        transforms=((2,cv2.INTER_CUBIC),(3,cv2.INTER_CUBIC)) if left>2 else ((3,cv2.INTER_CUBIC),(4,cv2.INTER_LINEAR))
        for scale,interpolation in transforms:
            rows,_=detector.ocr(cv2.resize(crop,None,fx=scale,fy=scale,
                               interpolation=interpolation),use_det=False,use_cls=False)
            values={parse_timer(text) for text,score in rows or [] if score>=.75 and parse_timer(text)}
            if len(values)>1:return None
            if not values:break
            value=values.pop()
            if expected is not None and value[1]!=expected:return None
            votes.append(value)
            if len(set(votes))>1:return None
            if len(votes)>=2:return value
    return None


def read_players_quick(detector,image,targets,known):
    """Bounded fresh-frame polling for autoplay clips lasting seconds.

    Known duration rejects inconsistent OCR; it never supplies a timer.
    Unreadable digits stay unknown and are retried on the next frame.
    """
    readings={}
    detector.zero_duration_players=set()
    for name,target in targets.items():
        x,y,w,h=target.button;state=glyph_state(image,target.button)
        control=image[max(0,y):y+h,max(0,x):x+w]
        if (getattr(target,'state',None)=='locked' and state=='idle' and control.size
                and np.median(cv2.cvtColor(control,cv2.COLOR_BGR2GRAY))>80):
            readings[name]=Reading('locked');continue
        expected=getattr(known.get(name),'total',None)
        timer=compact_timer_consensus(detector,image,target.button,expected)
        if timer:
            readings[name]=Reading(state,*timer)
            continue
        for extent,threshold in ((5.2,False),(5.65,True)):
            crop=image[max(0,y):min(image.shape[0],y+h),
                       max(0,round(x+w*1.85)):min(image.shape[1],round(x+w*extent))]
            if not crop.size:break
            if threshold:
                crop=cv2.threshold(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
            values,_=detector.ocr(cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST),use_det=False,use_cls=False)
            for text,score in values or []:
                if score>=.9 and re.fullmatch(r'0:00\s*[/|]\s*0:00',text.strip()):
                    detector.zero_duration_players.add(name)
                candidate=parse_timer(text) if score>=.75 else None
                if candidate and (expected is None or candidate[1]==expected):
                    timer=candidate;break
            if timer:break
        readings[name]=Reading(state,*(timer or (None,None)))
    return readings


def read_players(detector, image, targets, verify_terminal=False):
    readings = {}
    detector.zero_duration_players=set()
    for name, target in targets.items():
        x, y, w, h = target.button
        state=glyph_state(image,target.button)
        # Explicit prerequisite text plus the still-pale disabled control is
        # a lock, even when its play triangle looks like an idle button.
        # Recheck the pixels on every sample: after unlock the dark control
        # must be read normally, never held locked by historical metadata.
        button=image[max(0,y):y+h,max(0,x):x+w]
        if getattr(target,'state',None)=='locked' and state=='idle' and button.size and np.median(cv2.cvtColor(button,cv2.COLOR_BGR2GRAY))>80:
            readings[name]=Reading('locked');continue
        history=getattr(detector,'timer_history',{}).get(name)
        geometry=(image.shape[:2],target.button)
        left = max(0, round(x+w*1.85))
        top, bottom = max(0, y), min(image.shape[0], y+h)
        timer = None
        attempts=[]
        votes=[];recheck=False;ambiguous=False;detected_fallback=False
        zero_votes=0;zero_duration_votes=0;zero_origin=False;contrast_verified=False
        # Repeated samples of an unchanged timer need no new inference.
        # Include state/verification mode and the whole local control strip.
        import hashlib
        strip=image[max(0,y-h//4):min(image.shape[0],y+h+h//4),
                    max(0,x):min(image.shape[1],round(x+w*7))]
        key=(geometry,state,verify_terminal,hashlib.blake2b(strip.tobytes(),digest_size=16).digest())
        cached=getattr(detector,'player_read_cache',{}).get(name)
        if cached and cached[0]==key:
            readings[name]=Reading(state,*(cached[1] or (None,None)))
            continue
        previous=history['timer'] if history and history['geometry']==geometry else None
        # The full reader establishes new durations with its independent field
        # checks. Only shortcut a clock whose duration was already verified.
        timer=compact_timer_consensus(detector,image,target.button,previous[1] if previous else None)
        if timer:
            contrast_verified=True
        # Sharpened cubic scaling sometimes merges tiny digits and the slash.
        # Retry a different resampling of the same pixels before giving up.
        for extent, interpolation, scale, mode in ((5.2,cv2.INTER_NEAREST,2,'original'),
                                      (5.65,cv2.INTER_NEAREST,2,'threshold'),
                                      (5.65,cv2.INTER_NEAREST,2,'tight'),
                                      (6.1, cv2.INTER_CUBIC,3,'original'),
                                      (5.65, cv2.INTER_LINEAR,3,'original'),
                                      (6.1, cv2.INTER_LINEAR,3,'original'),
                                      # Exclude the reset icon on the left and a
                                      # remote pointer just after a short timer.
                                      (4.8, cv2.INTER_NEAREST,3,'timer_only'),
                                      (4.8, cv2.INTER_NEAREST,2,'timer_only')):
            if contrast_verified:break
            right = min(image.shape[1], round(x+w*extent))
            crop_left=max(0,round(x+w*2)) if mode=='timer_only' else left
            crop = image[top:bottom, crop_left:right]
            if not crop.size: continue
            # Remote compression fades the small colon/slash. Recover them
            # from the actual pixels, never by inserting missing punctuation
            # into OCR text. A tighter vertical crop is a separate fallback.
            if mode == 'threshold':
                gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
                crop=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
            elif mode == 'tight':
                crop=crop[round(h*.2):round(h*.8)]
            enlarged = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=interpolation)
            rows, _ = detector.ocr(enlarged, use_det=False, use_cls=False)
            attempts.extend(rows or [])
            candidate=None
            for text, confidence in (rows or []):
                if confidence >= .75:
                    candidate = parse_timer(text)
                    if candidate:
                        if confidence>=.9 and candidate[0]==0:zero_votes+=1
                        break
                    normalized=re.sub(r'\s+','',text.replace('O','0').replace('o','0').replace('：',':'))
                    if confidence>=.9 and re.fullmatch(r'0{1,2}[:.]00[/|]0{1,2}[:.]00',normalized):
                        zero_votes+=1
                        zero_duration_votes+=1
            if timer is None and state=='idle' and zero_votes>=2:
                zero_origin=True
                break
            if candidate:
                if timer is None:
                    timer=candidate
                    previous=history['timer'] if history and history['geometry']==geometry else None
                    recheck=(state=='active' and timer[0]<=2 or
                        state=='idle' and timer[0]==0 and getattr(detector,'fast_ui_ocr',False) is True or
                        previous and previous[1]!=timer[1] or
                        verify_terminal and state=='idle' or
                        state=='idle' and 0<timer[0]<timer[1] or
                        previous and previous[1]==timer[1] and timer[0]<previous[0]-1 and
                        (history['state']=='active' or state=='idle' and previous[0]>=previous[1]-1))
                if candidate[1]==timer[1] or recheck:votes.append(candidate)
                if not recheck:break
                if (previous and previous[1]==timer[1] and not verify_terminal
                        and state=='active' and timer[0]<=2
                        and len(votes)>=2 and all(value==timer for value in votes)):
                    break
            elif extent==5.2 and getattr(detector,'fast_ui_ocr',False) is True:
                # A short timer often occupies only a small part of the strip;
                # reset glyphs/remote cursor confuse recognition-only OCR.
                # Detect its actual text box before trying eight resamplings.
                padded=image[max(0,y-h//4):min(image.shape[0],y+h+h//4),
                    max(0,round(x+w*1.6)):min(image.shape[1],round(x+w*7))]
                if padded.size:
                    rows,_=detector.ocr(cv2.resize(padded,None,fx=3,fy=3,
                        interpolation=cv2.INTER_CUBIC),use_cls=False)
                    parsed=[parse_timer(text) for _,text,score in rows or [] if score>=.85]
                    parsed=[value for value in parsed if value is not None]
                    if len(set(parsed))==1:
                        # Re-enter the normal candidate/consensus path on the
                        # next transform; no invented duration or completion.
                        timer=parsed[0];recheck=True;votes.append(timer);detected_fallback=True
        if recheck:
            counts=Counter(votes)
            winner,count=counts.most_common(1)[0]
            if count>=2 and count>len(votes)/2:
                if winner!=timer:
                    if not hasattr(detector,'timer_corrections'):detector.timer_corrections={}
                    detector.timer_corrections[name]={'initial':timer,'confirmed':winner,'votes':votes,
                        'method':'same_frame_resampling_consensus'}
                timer=winner
            elif len(counts)>1:
                timer=None;ambiguous=True
            elif detected_fallback and count<2:
                timer=None;ambiguous=True
        if timer is None and not ambiguous and not zero_origin:
            # A moving remote timer can be slightly misaligned with the icon.
            # Detect the text inside a wider, vertically padded timer crop;
            # require the same strict complete timer syntax and confidence.
            padded=image[max(0,y-h//4):min(image.shape[0],y+h+h//4),
                         max(0,round(x+w*1.6)):min(image.shape[1],round(x+w*7))]
            if padded.size:
                enlarged=cv2.resize(padded,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
                rows,_=detector.ocr(enlarged,use_cls=False)
                for quad,text,confidence in rows or []:
                    if confidence>=.75:
                        timer=parse_timer(text)
                        if timer:break
        if timer is None and not zero_origin and getattr(detector,'fast_ui_ocr',False) is True:
            timer=faded_timer_consensus(detector,image,target.button)
            if timer:
                contrast_verified=True
                if not hasattr(detector,'timer_corrections'):detector.timer_corrections={}
                detector.timer_corrections[name]={'confirmed':timer,'method':'same_frame_contrast_consensus'}
        if timer is None and state in ('idle','active') and getattr(detector,'fast_ui_ocr',False) is True:
            # A verified literal zero plus an independent duration can establish
            # origin even when full-strip punctuation OCR was ambiguous.
            current=current_field_consensus(detector,image,target.button)
            duration=duration_field_consensus(detector,image,target.button) if current==0 else None
            if current==0 and duration is not None:
                timer=(0,duration);contrast_verified=True
                if not hasattr(detector,'timer_corrections'):detector.timer_corrections={}
                detector.timer_corrections[name]={'confirmed':timer,'method':'independent_zero_origin_and_duration'}
        previous=history['timer'] if history and history['geometry']==geometry else None
        matching_duration=bool(timer and previous and timer[1]==previous[1])
        if (not contrast_verified and getattr(detector,'fast_ui_ocr',False) is True and state in ('idle','active')
                and (timer is None or (timer[0]<=2 and (state=='active' or timer[0]==0)
                     and not matching_duration) or (previous and timer[1]!=previous[1]))):
            # Full-strip OCR can consistently turn a faint 38 into 30. Read
            # both literal fields independently; historical duration alone
            # must never manufacture a current timer reading.
            from audio_lab.capture_end_evidence import terminal_field_agreement
            fields=terminal_field_agreement(detector,image,target.button)
            if fields and 0<=fields[0]<=fields[1] and fields[1]>0:
                if fields!=timer:
                    if not hasattr(detector,'timer_corrections'):detector.timer_corrections={}
                    detector.timer_corrections[name]={'initial':timer,'confirmed':fields,
                        'method':'independent_literal_timer_fields'}
                timer=fields;contrast_verified=True
        if verify_terminal and state=='idle' and getattr(detector,'fast_ui_ocr',False) is True:
            current=current_field_consensus(detector,image,target.button)
            duration=duration_field_consensus(detector,image,target.button)
            if current is not None and duration is not None and current<=duration:
                if not hasattr(detector,'timer_corrections'):detector.timer_corrections={}
                detector.timer_corrections[name]={'initial':timer,'confirmed':(current,duration),
                    'method':'independent_current_and_duration_fields'}
                timer=(current,duration);contrast_verified=True
        previous=history['timer'] if history and history['geometry']==geometry else None
        duration_conflict=bool(timer and previous and timer[1]!=previous[1])
        stable_duration=bool(timer and previous and previous[1]==timer[1]
                             and len(votes)>=1 and all(value==timer for value in votes))
        if (timer and not contrast_verified and not stable_duration
                and (timer[0]<=2 and (state=='active' or timer[0]==0) or duration_conflict)
                and getattr(detector,'fast_ui_ocr',False) is True):
            duration=duration_field_consensus(detector,image,target.button)
            if duration is not None and duration!=timer[1] and timer[0]<=duration:
                if not hasattr(detector,'timer_corrections'):detector.timer_corrections={}
                detector.timer_corrections[name]={'initial':timer,'confirmed':(timer[0],duration),
                    'method':'independent_duration_field_consensus'}
                timer=(timer[0],duration)
            elif duration is None:
                # Conflicting full-strip OCR is not a verified new duration.
                # Keep the sample unknown until fresh pixels corroborate it;
                # never substitute historical numbers as current evidence.
                zero_origin=bool(timer[0]==0 and
                    (zero_votes>=2 or zero_current_consensus(detector,image,target.button)))
                timer=None
        if timer is None and not previous:
            # First contact also needs the tight clock crop: full-height OCR
            # can erase the final digit on a small six-second player.
            timer=compact_timer_consensus(detector,image,target.button)
        if timer is None and getattr(detector,'fast_ui_ocr',False) is True:
            if not hasattr(detector,'timer_failures'):detector.timer_failures={}
            detector.timer_failures[name]=attempts
            if zero_duration_votes<2 and current_field_consensus(detector,image,target.button)==0:
                # Isolate the duration field when the full strip's slash is
                # unreadable. Both literal fields need independent consensus.
                duration_button=(x+w*1.6,y,w,h)
                if current_field_consensus(detector,image,duration_button)==0:
                    zero_duration_votes=2
        if timer is None and zero_duration_votes>=2:
            detector.zero_duration_players.add(name)
        if not hasattr(detector,'timer_history'):detector.timer_history={}
        if timer:detector.timer_history[name]={'timer':timer,'state':state,'geometry':geometry}
        # Cache successes only; unreadable samples must get another chance.
        if timer:
            if not hasattr(detector,'player_read_cache'):detector.player_read_cache={}
            detector.player_read_cache[name]=(key,timer)
        readings[name] = Reading(state, *(timer or ((0,None) if zero_origin else (None,None))))
    return readings


class Segment:
    def __init__(self):
        self.started = False
        self.done = False
        self.previous = None
        self.last_progress = None
        self.idle_since = None
        self.ended_samples = 0
        self.total = None
        self.expected_end = None
        self.started_at = None
        self.backward_candidate = None

    def seed(self, reading):
        if reading.total is not None:
            self.total = reading.total

    def near_end(self, now):
        return self.expected_end is not None and now >= self.expected_end

    def observe(self, reading, now):
        if self.done: return
        # A confirmed origin with unknown duration is useful before Play,
        # but is not a complete numeric timer or completion evidence.
        if reading.current is not None and reading.total is None:
            reading=Reading(reading.state)
        previous = self.previous
        previous_progress_at = self.last_progress
        reset_candidate = bool(self.started and reading.state == 'idle' and reading.current == 0
                               and previous and previous.current is not None
                               and previous.current >= previous.total-1)
        if reading.state == 'active':
            # Idle timestamps belong to the previous play. Start the stall
            # clock when this play actually begins, even if its first timer
            # is briefly unreadable during the autoplay transition.
            if not self.started:
                self.last_progress = now
                self.started_at = now
                if self.total is not None:
                    self.expected_end = now+self.total
            self.started = True
            self.idle_since = None
            self.ended_samples = 0
        if reading.current is not None:
            if previous and previous.total is not None and reading.total != previous.total:
                raise RuntimeError('音频总时长变化，可能换题或时间误读；停止本轮。')
            # Idle controls commonly retain the last round's final timestamp.
            # Their first active sample legitimately starts at zero. Compare
            # progress only between consecutive active samples of this play.
            if (previous and previous.current is not None and previous.state == 'active' and reading.state == 'active'
                    and reading.current < previous.current):
                startup_reset = (self.started_at is not None and now-self.started_at <= 3
                                 and previous.current >= previous.total-1 and reading.current <= 2)
                if not startup_reset:
                    # One lower OCR value is not proof of a seek. Confirm the
                    # new timeline on a second progressing sample; a genuine
                    # manual seek is then followed rather than ending the run.
                    candidate = self.backward_candidate
                    if candidate is None or not candidate <= reading.current <= candidate+2:
                        self.backward_candidate = reading.current
                        return
                self.backward_candidate = None
                self.last_progress = now
                self.idle_since = None
            else:
                self.backward_candidate = None
            if not reset_candidate and (previous is None or reading.current != previous.current):
                self.last_progress = now
            self.total = reading.total
            if reading.state == 'active':
                self.expected_end = now+reading.total-reading.current
        ended = False
        # Missing timer text is not evidence of a pause. Combine the last
        # observed duration/progress with two clear stopped-icon observations.
        if self.started and reading.state == 'idle' and reading.current is None:
            ended = self.near_end(now)
        if self.started and reading.state == 'idle' and reading.current is not None:
            ended = reading.current == reading.total
            # Some players reset to zero after finishing. Require an observed
            # near-end sample and enough elapsed time to reach the end.
            if (not ended and reading.current == 0 and previous and previous.current is not None
                    and previous.current >= previous.total-1 and previous_progress_at is not None):
                ended = now-previous_progress_at >= previous.total-previous.current
            if not ended:
                if self.idle_since is None: self.idle_since = now
                if now-self.idle_since > 3:
                    raise PlaybackEvidenceError('音频提前停止或暂停，未判定播完；不会点击下一条。')
        if ended:
            if reading.current == 0: self.last_progress = previous_progress_at
            self.ended_samples += 1
            if self.ended_samples >= 2: self.done = True
        elif reading.state != 'unknown': self.ended_samples = 0
        if reading.current is not None:
            # Preserve the last near-end sample during a reset confirmation.
            if not reset_candidate: self.previous = reading
        if (self.started and reading.state == 'active' and self.last_progress is not None
                and (reading.current is not None or self.total is None or now > self.expected_end+15)
                and now-self.last_progress > 15):
            raise PlaybackStalled('播放进度超过 15 秒没有前进，已停止等待。')


class RoundTracker:
    def __init__(self, expected=('Input', 'A', 'B'), known=None):
        self.expected = tuple(expected)
        self.segments = {name: Segment() for name in expected}
        self.unobserved_terminal = {}
        for name, reading in (known or {}).items():
            if name in self.segments: self.segments[name].seed(reading)

    def observe(self, readings, now):
        active = [name for name, reading in readings.items() if reading.state == 'active']
        if len(active) > 1: raise PlaybackStalled('检测到多个播放图标，先只读核对响应，禁止直接重播。')
        for name in self.expected:
            if name not in readings: continue
            if name in active:
                if self.segments[name].done: raise PlaybackEvidenceError('已结束的片段再次开始，停止本轮。')
                prior = self.expected[:self.expected.index(name)]
                for other in prior:
                    segment = self.segments[other]
                    # A following autoplay item confirms an immediately preceding
                    # near-end transition, but never a segment not observed playing.
                    previous = segment.previous
                    if (segment.started and not segment.done
                            and ((previous and previous.current is not None and previous.current >= previous.total-1)
                                 # Observation starts up to one polling interval
                                 # after playback. A visible successor confirms
                                 # that small timing uncertainty at the boundary.
                                 or segment.near_end(now+.75))
                            and readings.get(other, Reading('unknown')).state == 'idle'):
                        segment.done = True
                    if not segment.done:
                        raise PlaybackEvidenceError('自动播放跳过了尚未确认完成的片段，停止本轮。')
            self.segments[name].observe(readings[name], now)
        # A short autoplay item can finish entirely between OCR observations.
        # A retained end clock alone cannot prove it was recorded, but it must
        # not leave an unstarted segment waiting forever either. Require a
        # completed predecessor and repeated stable terminal observations.
        for index, name in enumerate(self.expected):
            segment = self.segments[name]
            reading = readings.get(name, Reading('unknown'))
            terminal = (not segment.started
                        and all(self.segments[p].done for p in self.expected[:index])
                        and reading.state == 'idle' and reading.total is not None
                        and reading.total > 0 and reading.current == reading.total
                        and not active)
            if not terminal:
                self.unobserved_terminal.pop(name, None)
                continue
            prior = self.unobserved_terminal.get(name)
            if prior is None or prior[1] != reading.total:
                self.unobserved_terminal[name] = (now, reading.total, 1)
            else:
                self.unobserved_terminal[name] = (prior[0], prior[1], prior[2]+1)
                if now-prior[0] >= (1 if index>0 else 5) and prior[2]+1 >= 3:
                    raise PlaybackStartMissed(
                        f'{name} 已连续显示结束 {reading.total}/{reading.total} 秒，'
                        '但未观察到播放开始，可能漏过短音频；结束核对已停止等待。'
                        '原始录音已保留，未消耗完整重录次数；需核验本题录音，未判为完成。')
        return all(segment.done for segment in self.segments.values())

    def summary(self, readings):
        parts = []
        for name in self.expected:
            segment = self.segments[name]
            reading = readings.get(name, Reading('unknown'))
            timer = f'{reading.current}/{reading.total}秒' if reading.current is not None else '时间未读清'
            if reading.current is None and segment.total is not None:
                timer = f'总长 {segment.total} 秒，按已读时长跟踪并等待画面确认'
            state = '已结束' if segment.done else '播放中' if reading.state == 'active' else '等待'
            parts.append(f'{name} {state} {timer}')
        return '；'.join(parts)


