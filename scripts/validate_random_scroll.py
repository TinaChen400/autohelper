"""Seeded random distances and walks on real archived page pixels."""
import json,random,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    import cv2
    from vision import Detector
    from conversation_form import checked_screen,KEYS
    from conversation_form_prefetch import reuse
    from scripts.benchmark_scroll_tracking import scroll
    out=ROOT/'artifacts/random_scroll_validation';out.mkdir(exist_ok=True)
    detector=Detector();rng=random.Random(20261112);rows=[];binds=[]
    cases=[('20261104_185516_215636',('speaker',)),('20261112_073031_891467',('speaker',)),
        ('20261112_083913_725163',('speaker',)),('20261112_085553_653736',('speaker',)),
        ('20261111_131817_815232',KEYS),('20261111_120309_388926',KEYS)]
    for name,keys in cases:
        image=cv2.imread(str(ROOT/'artifacts/conversation_auto'/name/'before_fill.png'))
        start=time.monotonic()
        try:screen=checked_screen(detector,image,keys=keys)
        except RuntimeError as exc:
            binds.append({'folder':name,'bound':False,'error':str(exc)});continue
        binds.append({'folder':name,'bound':True,'ocr_seconds':round(time.monotonic()-start,3),'row_count':len(screen['rows'])})
        offsets=[rng.randint(-650,650) for _ in range(24)]
        position=0
        for _ in range(16):position=max(-650,min(650,position+rng.randint(-230,230)));offsets.append(position)
        offsets.extend([650,0,-650,0])  # Return after leaving the viewport.
        flow=SimpleNamespace(prefetched_form=(image,screen),grab=None,hwnd=0,status=lambda s:None)
        for index,dy in enumerate(offsets):
            shifted=scroll(image,dy);flow.grab=lambda h:(shifted,None)
            start=time.monotonic();result=reuse(flow);seconds=time.monotonic()-start
            boxes=[r['label_box'] for r in screen['rows']]+[b for r in screen['rows'] for b in r['options'].values()]
            visible=all(b[1]+dy>=round(image.shape[0]*.12) and b[1]+b[3]+dy<=round(image.shape[0]*.92) for b in boxes)
            error=None
            if result:
                error=max(max(abs(new['options'][k][0]-old['options'][k][0]),
                    abs(new['options'][k][1]-old['options'][k][1]-dy)) for old,new in zip(screen['rows'],result[1]['rows']) for k in old['options'])
                if error>2 or not visible:raise RuntimeError('Unsafe relocation: '+str((name,dy,error,visible)))
            rows.append({'folder':name,'step':index,'dy':dy,'fully_visible':visible,
                'tracked':result is not None,'coordinate_error':int(error) if error is not None else None,'seconds':round(seconds,4)})
        report={'seed':20261112,'bindings':binds,'rows':rows,'website_operated':False,'unseen_document_pixels':'white padding; form pixels are from archived captures'}
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        own=[r for r in rows if r['folder']==name]
        print(name,'tracked',sum(r['tracked'] for r in own),'visible',sum(r['fully_visible'] for r in own),'of',len(own),flush=True)


if __name__=='__main__':main()
