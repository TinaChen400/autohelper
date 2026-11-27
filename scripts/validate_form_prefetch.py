"""Benchmark production form binding/reuse on saved real pages, no live input."""
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    import cv2
    import numpy as np
    from vision import Detector
    from conversation_form import checked_screen
    from conversation_form_prefetch import reuse
    detector=Detector();rows=[]
    for folder in ('20261112_073031_891467','20261112_083913_725163','20261112_085553_653736'):
        image=cv2.imread(str(ROOT/'artifacts/conversation_auto'/folder/'before_fill.png'))
        start=time.monotonic();screen=checked_screen(detector,image,keys=('speaker',));bind=time.monotonic()-start
        flow=SimpleNamespace(prefetched_form=(image,screen),grab=lambda h:(image,None),hwnd=0,status=lambda s:None)
        start=time.monotonic();cached=reuse(flow);elapsed=time.monotonic()-start
        assert cached is not None
        # Simulate a scroll/changed viewport; stale coordinates MUST be rejected.
        shifted=np.roll(image,60,axis=0);flow.grab=lambda h:(shifted,None)
        rejected=reuse(flow) is None;assert rejected
        rows.append({'folder':folder,'full_form_ocr_seconds':round(bind,3),'reuse_seconds':round(elapsed,3),
            'reuse_without_ocr':True,'moved_page_rejected':rejected})
        print(rows[-1],flush=True)
    out=ROOT/'artifacts/form_prefetch_validation';out.mkdir(exist_ok=True)
    (out/'report.json').write_text(json.dumps({'rows':rows,'live_ui_operated':False,
        'limitations':'Frozen saved screenshots measure local form OCR/reuse only; fresh identity checks and live scrolling still take time.'},indent=2),encoding='utf-8')


if __name__=='__main__':main()
