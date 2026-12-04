"""Recognize short UI labels without decoding long paragraphs and waveforms."""
import cv2
import numpy as np
import hashlib


def timer_text_lines(engine,image):
    """Keep long browser addresses; skip long body paragraphs for rescue OCR."""
    from isolated_ocr import IsolatedOCR
    if isinstance(engine,IsolatedOCR):return engine.request('timer_lines',image)
    boundary=max(1,round(image.shape[0]*.16))
    top=ui_text_lines(engine,image[:boundary],max_aspect=100)
    body=ui_text_lines(engine,image[boundary:],max_aspect=42)
    return top+[(np.asarray(q)+[0,boundary],text,score) for q,text,score in body]


def ui_text_lines(engine,image,max_aspect=42):
    # One IPC request keeps detection and recognition on the same serialized engine.
    from isolated_ocr import IsolatedOCR
    if isinstance(engine,IsolatedOCR):return engine.ui_lines(image,max_aspect=max_aspect)
    trace=getattr(engine,'ocr_diagnostic_callback',None)
    if callable(trace):trace('ui_detect_start',shape=list(image.shape),max_aspect=max_aspect)
    # Detection is inexpensive. Long transcript/description lines dominate
    # recognition and pad every other item in their recognition batch.
    boxes,_=engine(image,use_rec=False,use_cls=False)
    if callable(trace):trace('ui_detect_complete',boxes=len(boxes) if boxes is not None else 0)
    kept=[];crops=[]
    for box in boxes or []:
        q=np.asarray(box,dtype=np.float32)
        x,y=np.floor(q.min(axis=0)).astype(int)
        right,bottom=np.ceil(q.max(axis=0)).astype(int)
        x,y=max(0,x),max(0,y)
        right,bottom=min(image.shape[1],right),min(image.shape[0],bottom)
        w,h=right-x,bottom-y
        if h<3 or w<3 or w/h>max_aspect:continue
        # Retain the detector's quadrilateral and use its perspective crop,
        # exactly as the normal RapidOCR recognition path does.
        kept.append(q)
    if not kept:return []
    crops=engine.get_crop_img_list(image,np.asarray(kept))
    # Re-detect geometry on every frame, but only decode changed text pixels.
    # Coordinates are NEVER cached: scrolling/selection changes still use
    # the current detector boxes and the normal independent click checks.
    cache=getattr(engine,'ui_crop_cache',None)
    if not isinstance(cache,dict):cache={}
    keys=[(crop.shape,crop.dtype.str,hashlib.blake2b(crop.tobytes(),digest_size=16).digest()) for crop in crops]
    missing=list(dict.fromkeys(key for key in keys if key not in cache))
    if missing:
        positions={key:index for index,key in enumerate(keys)}
        if callable(trace):
            units=sum(max(1.,crops[positions[key]].shape[1]/max(1,crops[positions[key]].shape[0])/18.) for key in missing)
            trace('ui_recognize_start',crops=len(missing),work_units=units)
        decoded,_=engine.text_rec([crops[positions[key]] for key in missing])
        if callable(trace):trace('ui_recognize_complete',crops=len(missing))
        if len(decoded)!=len(missing):raise ValueError('OCR recognition count mismatch')
        for key,value in zip(missing,decoded):cache[key]=value
    recognized=[cache[key] for key in keys]
    while len(cache)>256:cache.pop(next(iter(cache)))
    engine.ui_crop_cache=cache
    return [(q,text,float(score)) for q,(text,score) in zip(kept,recognized) if score>=.5]
