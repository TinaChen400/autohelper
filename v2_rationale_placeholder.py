"""V2 complete grey-template check, with only observed OCR substitutions."""
import cv2,numpy as np

def canonical(text):
    from conversation_rationale import normalized
    return (normalized(text).replace('requiredln12sentences','requiredin12sentences')
        .replace('lfyouchose','ifyouchose').replace('garbied','garbled')
        .replace('bothategoodorbotharebad','botharegoodorbotharebad'))

def verify(detector,image,field,contents):
    from conversation_rationale import OVERALL_PLACEHOLDER
    expected=canonical(OVERALL_PLACEHOLDER)
    proof={'accepted':False,'initial_read':contents,'field':list(field),'scaled_reads':[],
           'method':'v2_complete_grey_template_two_scales_exact_registered_aliases'}
    if canonical(contents)!=expected:return False,proof
    x,y,w,h=map(int,field)
    if min(x,y)<0 or min(w,h)<15 or x+w>image.shape[1] or y+h>image.shape[0]:return False,proof
    crop=image[y+5:y+h-5,x+6:x+w-6]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY);ink=gray[gray<210]
    if not len(ink):return False,proof
    proof['ink_tenth_percentile']=float(np.percentile(ink,10))
    if proof['ink_tenth_percentile']<110:return False,proof
    for scale in (2,3):
        rows=detector.ui_lines(cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC),max_aspect=120)
        ordered=sorted(rows or [],key=lambda r:(round(np.asarray(r[0])[:,1].mean()/20),np.asarray(r[0])[:,0].min()))
        text=' '.join(t for _,t,s in ordered if s>=.8)
        proof['scaled_reads'].append(text)
        if canonical(text)!=expected:return False,proof
    proof['accepted']=True
    return True,proof

def install(detector):
    import conversation_rationale as module
    original=module.verify_clipped_placeholder
    def wrapped(reader,image,field,contents):
        accepted,proof=original(reader,image,field,contents)
        if accepted or reader is not detector:return accepted,proof
        return verify(reader,image,field,contents)
    module.verify_clipped_placeholder=wrapped
    def restore():
        if module.verify_clipped_placeholder is wrapped:module.verify_clipped_placeholder=original
    return restore
