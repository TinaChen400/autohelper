"""Native saved forms and explicitly labelled resampling stress tests."""
import json,sys,time,hashlib
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    import cv2
    from vision import Detector
    from conversation_form import checked_screen,KEYS,NARRATOR_KEYS,control_box
    from conversation_form_prefetch import reuse
    def scroll(image,dy,submits):
        import numpy as np
        output=image.copy();h,w=image.shape[:2];top=round(h*.12)
        # The genuine reference fixture's Submit glyph starts at y=993;
        # .92*1080 rounds to 994 and previously moved one footer pixel.
        # Preserve the actually observed fixed control, including its border.
        bottom=min(round(h*.92),min((control_box(image,b) or b)[1]-2 for b in submits))
        output[top:bottom]=cv2.warpAffine(image[top:bottom],np.float32([[1,0,0],[0,1,dy]]),
            (w,bottom-top),borderValue=(255,255,255))
        return output
    out=ROOT/'artifacts/real_archive_acceptance';detector=Detector();calls=[];original=detector.ocr.request
    def counted(method,*a,**k):
        start=time.monotonic()
        try:return original(method,*a,**k)
        finally:calls.append({'method':method,'seconds':time.monotonic()-start})
    detector.ocr.request=counted;rows=[]
    cases=[('reference',ROOT/'artifacts/abt_nov5_video/ref_380.png',('speaker',)),
           ('five_ratings',ROOT/'artifacts/abt_nov5_video/std_460.png',KEYS),
           ('single_narrator',ROOT/'artifacts/conversation_auto/20261112_121903_719702/missing_player_observation.png',NARRATOR_KEYS)]
    for kind,path,keys in cases:
        before=hashlib.sha256(path.read_bytes()).hexdigest();native=cv2.imread(str(path))
        for scale in (1.,.85,1.15):
            image=native if scale==1 else cv2.resize(native,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            start=len(calls);began=time.monotonic();row={'case':kind,'source':str(path.relative_to(ROOT)),
                'scale':scale,'native_pixels':scale==1.,'resize_stress_only':scale!=1.,'source_sha256':before,'shape':image.shape}
            try:
                screen=checked_screen(detector,image,keys=keys)
                row.update(initial_ocr_requests=len(calls)-start,initial_seconds=time.monotonic()-began,
                           row_keys=[r['key'] for r in screen['rows']])
                state={'image':image};f=SimpleNamespace(prefetched_form=(image,screen),grab=lambda h:(state['image'],None),hwnd=0,status=lambda *a:None)
                before_calls=len(calls);steps=[]
                for dy in (0,-31,47,0):
                    state['image']=image if dy==0 else scroll(image,dy,screen['submit_boxes'])
                    t=time.monotonic();bound=reuse(f);elapsed=time.monotonic()-t
                    boxes=[r['label_box'] for r in screen['rows']]+[b for r in screen['rows'] for b in r['options'].values()]
                    visible=all(b[1]+dy>=round(image.shape[0]*.12) and b[1]+b[3]+dy<=round(image.shape[0]*.92) for b in boxes)
                    if bound is None:steps.append({'dy':dy,'reused':False,'fully_visible':visible,'seconds':elapsed});continue
                    error=max(max(abs(new['options'][k][0]-old['options'][k][0]),abs(new['options'][k][1]-old['options'][k][1]-dy))
                              for old,new in zip(screen['rows'],bound[1]['rows']) for k in old['options'])
                    assert error<=2,error
                    steps.append({'dy':dy,'reused':True,'fully_visible':visible,'coordinate_error':error,'seconds':elapsed})
                row.update(reuse_ocr_requests=len(calls)-before_calls,steps=steps,
                           passed=all(s['reused'] if s['fully_visible'] else not s['reused'] for s in steps) and len(calls)==before_calls)
            except Exception as exc:row.update(passed=False,error=str(exc),initial_ocr_requests=len(calls)-start)
            assert before==hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(row);(out/'form_validation.json').write_text(json.dumps({'cases':rows,'all_passed':all(r['passed'] for r in rows),
                'native_input':False,'ui_redrawn':False,'limits':'Scales .85/1.15 are mathematical resampling, not actual browser zoom/reflow. Scrolling is a coordinate transform of original pixels. No synthetic selected-state feedback or submission is claimed.'},ensure_ascii=False,indent=2),encoding='utf-8')
            print({k:v for k,v in row.items() if k not in ('steps',)},flush=True)
if __name__=='__main__':main()
