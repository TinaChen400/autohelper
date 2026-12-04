"""Read saved dual-rating startup pixels; never sends desktop input."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
def main():
    import cv2
    from vision import Detector,player_buttons,associate,classify_task
    im=cv2.imread(str(ROOT/'tests/fixtures/dec02_dual_startup_timeout/page.png'))
    d=Detector();d.player_layouts=[];began=time.monotonic()
    from dual_rating_startup import read
    result=read(d,im)
    if result is None:
        print([(t,float(s)) for q,t,s in getattr(d,'last_dual_startup_lines',[])],flush=True)
        raise RuntimeError('Bounded dual-form read did not confirm this saved page')
    targets,lines=result;buttons=player_buttons(im,threshold=170)
    result={'seconds':time.monotonic()-began,'lines':[{'box':q.tolist(),'text':t,'score':float(s)} for q,t,s in lines],
            'buttons':buttons,'targets':{n:vars(t) for n,t in targets.items()},'classification':classify_task(targets,lines,im.shape)}
    (ROOT/'artifacts/dec02_dual_startup_diagnostic.json').write_text(json.dumps(result,ensure_ascii=True),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True),flush=True)
if __name__=='__main__':main()
