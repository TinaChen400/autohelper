"""Offline paired OCR/tracking benchmark using archived pages and timings."""
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def scroll(image,dy):
    import cv2
    output=image.copy();h,w=image.shape[:2];top=round(h*.12);bottom=round(h*.92)
    output[top:bottom]=cv2.warpAffine(image[top:bottom],__import__('numpy').float32([[1,0,0],[0,1,dy]]),
        (w,bottom-top),borderValue=(255,255,255))
    return output


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    import cv2
    from vision import Detector
    from conversation_form import checked_screen,KEYS
    from conversation_form_prefetch import reuse
    out=ROOT/'artifacts/scroll_tracking_benchmark';out.mkdir(exist_ok=True)
    detector=Detector();rows=[]
    for name,keys in [('20261112_083913_725163',('speaker',)),('20261111_131817_815232',KEYS)]:
        image=cv2.imread(str(ROOT/'artifacts/conversation_auto'/name/'before_fill.png'))
        start=time.monotonic();screen=checked_screen(detector,image,keys=keys);initial=time.monotonic()-start
        for dy in (-120,-60,60,120):
            shifted=scroll(image,dy)
            flow=SimpleNamespace(prefetched_form=(image,screen),grab=lambda h:(shifted,None),hwnd=0,status=lambda s:None)
            start=time.monotonic();result=reuse(flow);seconds=time.monotonic()-start
            row={'folder':name,'dy':dy,'initial_ocr_seconds':round(initial,3),
                'tracking_seconds':round(seconds,3),'tracked':result is not None,'coordinate_errors':[]}
            if result is not None:
                for old,new in zip(screen['rows'],result[1]['rows']):
                    for option,box in old['options'].items():
                        moved=new['options'][option]
                        row['coordinate_errors'].append(int(max(abs(moved[0]-box[0]),abs(moved[1]-box[1]-dy))))
                assert max(row['coordinate_errors'])<=2
            if dy==60:
                start=time.monotonic()
                try:
                    checked_screen(detector,shifted,keys=keys)
                    row['fresh_ocr_succeeded']=True
                except RuntimeError as exc:
                    row['fresh_ocr_succeeded']=False
                    row['fresh_ocr_error']=str(exc)
                row['fresh_ocr_after_scroll_seconds']=round(time.monotonic()-start,3)
            rows.append(row)
            (out/'progress.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
            print(row,flush=True)
        # Zoom changes geometry; fixed-size template reuse must refuse it.
        zoomed=cv2.resize(image,None,fx=1.05,fy=1.05)[:image.shape[0],:image.shape[1]]
        flow=SimpleNamespace(prefetched_form=(image,screen),grab=lambda h:(zoomed,None),hwnd=0,status=lambda s:None)
        rows.append({'folder':name,'zoom_rejected':reuse(flow) is None})
    models=json.loads((ROOT/'artifacts/nov12_reference_validation/report.json').read_text(encoding='utf-8'))['rows']
    scenarios=[]
    for m in models:
        for r in rows:
            if 'fresh_ocr_after_scroll_seconds' not in r:continue
            baseline=(r['fresh_ocr_after_scroll_seconds'] if r['fresh_ocr_succeeded'] else r['initial_ocr_seconds'])
            old=m['seconds']+baseline
            new=max(m['seconds'],r['initial_ocr_seconds'])+r['tracking_seconds']
            scenarios.append({'model_recording':m['source'],'page':r['folder'],'old_serial_seconds':round(old,3),
                'new_overlapped_seconds':round(new,3),'estimated_saved_seconds':round(old-new,3),
                'baseline':'successful shifted-page OCR' if r['fresh_ocr_succeeded'] else 'initial successful OCR; excludes failed-scroll retry overhead'})
    (out/'report.json').write_text(json.dumps({'rows':rows,'timing_scenarios':scenarios,
        'website_operated':False,'scrolls_are_simulated':True,
        'limitations':'Parallel timing is a scheduling estimate from measured saved-input durations. Startup, real scrolling, focus, fresh identity checks, clicks and recording remain additional costs.'},indent=2),encoding='utf-8')


if __name__=='__main__':main()
