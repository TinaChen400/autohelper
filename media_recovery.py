"""Use the site's explicit replacement control for an unavailable comparison."""
import re
import time
import numpy as np
from rating_reader import question_marker


def replacement_button(lines):
    failures=[];buttons=[]
    for quad,text,score in lines:
        if score<.8:continue
        clean=re.sub(r'[^a-z]','',text.lower())
        points=np.asarray(quad);x,y=points.min(axis=0);right,bottom=points.max(axis=0)
        box=(int(x),int(y),int(right-x),int(bottom-y))
        if clean.endswith('mediafailedtoload') and len(clean)-len('mediafailedtoload')<=2:failures.append(box)
        if clean.endswith('loadanewcomparison') and len(clean)-len('loadanewcomparison')<=2:buttons.append(box)
    matches=[button for button in buttons if any(
        failure[0]<button[0] and abs(failure[1]-button[1])<max(40,failure[3]*3)
        for failure in failures)]
    return matches[0] if len(matches)==1 else None


def replace_failed_media(flow,image):
    lines=flow.detector.ui_lines(image[:round(image.shape[0]*.5)])
    box=replacement_button(lines)
    if box is None:return False
    marker=question_marker(lines)
    key=tuple(marker) or tuple(box)
    attempts=getattr(flow,'media_replacement_attempts',{})
    count,last=attempts.get(key,(0,0))
    if count>=2 or time.monotonic()-last<5:return False
    flow.status('网页音频加载失败，正在点击 Load a new comparison；新题播放器齐全后继续。')
    def verify():
        latest=flow.grab(flow.hwnd)[0]
        current=flow.detector.ui_lines(latest[:round(latest.shape[0]*.5)])
        new_box=replacement_button(current)
        if new_box is None or any(abs(a-b)>4 for a,b in zip(box,new_box)):
            raise RuntimeError('媒体错误按钮已变化，重新核对后再加载。')
    flow.mouse.click_box(box,image.shape,before_press=verify)
    attempts[key]=(count+1,time.monotonic());flow.media_replacement_attempts=attempts
    import cv2
    evidence=flow.directory/f'media_failed_replacement_{time.time_ns()}.png'
    cv2.imwrite(str(evidence),image)
    flow.log('media_failed_comparison_replaced',marker=marker,attempt=count+1,evidence=str(evidence),
             control='Load a new comparison',rated_unavailable_media=False)
    flow.mouse.wait_observation(1.5)
    return True
