"""Recognize supported conversation instructions from the original GUI entry."""
import re
import numpy as np


def read_entry_profile(detector,image):
    """Use the production header/control region, never the lower form."""
    # Match reference_start_view so the following original workflow can use
    # the exact-pixel cache instead of decoding the same controls again.
    detector.last_entry_lines=()
    detector.last_entry_header_lines=()
    lines=detector.ui_lines(image[:round(image.shape[0]*.6)],max_aspect=18)
    detector.last_entry_lines=lines
    return entry_profile(detector,image,lines)


def entry_profile(detector,image,lines):
    from conversation_reference import is_reference_task,persona_header_profile
    from conversation_task_profile import no_reference_start_profile
    title=any(s>=.75 and 'ttsmultiturnconversationelo' in re.sub('[^a-z]','',t.lower()) for _,t,s in lines)
    family_hint=any(s>=.75 and 'ttsmulti' in (v:=re.sub('[^a-z]','',t.lower())) and 'conversation' in v
                    for _,t,s in lines)
    headings=[np.asarray(q) for q,t,s in lines if q is not None and s>=.8
              and re.sub('[^a-z]','',t.lower())=='conversationa']
    # A misread task title must not discard explicit instructions above a
    # uniquely observed Conversation A. The full rubric still decides type.
    if not title and len(headings)!=1:return 'unverified_conversation' if family_hint else None
    if title and is_reference_task(lines):return 'reference_persona'
    if no_reference_start_profile(lines):return 'no_reference_listen_first'
    # Short control OCR intentionally skips the long instruction paragraph.
    # Read only its actual visible region above Conversation A, once. Do not
    # scroll to a form or infer a no-reference task from missing controls.
    if len(headings)!=1:return 'unverified_conversation'
    end=int(headings[0][:,1].min())
    if not 0<end<image.shape[0]*.8:return None
    header=detector.ui_lines(image[:end],max_aspect=120)
    detector.last_entry_header_lines=header
    if not isinstance(header,(list,tuple)):return 'unverified_conversation'
    if no_reference_start_profile(header):return 'no_reference_listen_first'
    if persona_header_profile(header):return 'reference_persona'
    # Production supplies native-resolution pixels. A display-scaled or
    # unreadable paragraph must stop after this one bounded header read;
    # repeated enlargement did not recover the saved incident and delayed
    # the first actionable status. Never infer missing instruction words.
    return 'unverified_conversation'


def save_entry_audit(root,image,detector,profile,seconds,error=None):
    """Retain the first actual read, including unmatched and failed entries."""
    from pathlib import Path
    from datetime import datetime
    import cv2
    from audio_lab.durable_io import write_json
    folder=Path(root)/'artifacts/entry_routing'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True,exist_ok=False)
    valid=isinstance(image,np.ndarray) and image.size>0
    if valid and not cv2.imwrite(str(folder/'page.png'),image):raise OSError('入口证据截图保存失败')
    def rows(name):
        value=getattr(detector,name,())
        if not isinstance(value,(tuple,list)):return []
        return [{'quad':None if q is None else np.asarray(q).tolist(),'text':t,'score':float(s)} for q,t,s in value]
    write_json(folder/'route.json',{'profile':profile,'state':'failed' if error else 'unmatched' if profile is None else 'unverified' if profile=='unverified_conversation' else 'recognized',
        'seconds':round(seconds,3),'image_shape':list(image.shape) if valid else None,
        'gui_entry':'legacy','desktop_input_sent':False,'error':error,
        'short_lines':rows('last_entry_lines'),'header_lines':rows('last_entry_header_lines')})
    return folder
