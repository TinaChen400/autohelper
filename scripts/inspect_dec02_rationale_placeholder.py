"""Read the retained incident field; no desktop input."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def main():
    import cv2
    from vision import Detector
    from conversation_rationale import locate,field_text,normalized
    folder=Path('artifacts/conversation_auto/20261202_103244_265181')
    image=cv2.imread(str(folder/'before_fill.png'));d=Detector()
    field=locate(d.ui_lines(image,max_aspect=120),image,d)
    text=field_text(d,image,field)
    print(json.dumps({'field':field,'contents':text,'normalized':normalized(text)},ensure_ascii=True))
    for scale in (3,4):
        x,y,w,h=field
        rows=d.ui_lines(cv2.resize(image[y+5:y+h-5,x+6:x+w-6],None,fx=scale,fy=scale),max_aspect=120)
        print(json.dumps({'scale':scale,'lines':[(t,float(s)) for q,t,s in rows]},ensure_ascii=True),flush=True)
        import numpy as np
        for q,t,s in rows:
            if 'chose' in t.lower():
                top,bottom=np.asarray(q)[:,1].min()/scale,np.asarray(q)[:,1].max()/scale
                crop=image[y+5+max(0,int(top)-3):y+5+int(bottom)+4,x+6:x+w-6]
                out,_=d.ocr(cv2.resize(crop,None,fx=3,fy=3),use_det=False,use_cls=False)
                print(json.dumps({'direct_tail':out},ensure_ascii=True),flush=True)
                gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY);cols=np.flatnonzero((gray<210).any(axis=0))
                if len(cols):
                    cut=crop[:,max(0,int(cols[0])-3):min(crop.shape[1],int(cols[-1])+4)]
                    out,_=d.ocr(cv2.resize(cut,None,fx=3,fy=3),use_det=False,use_cls=False)
                    print(json.dumps({'trimmed_tail':out},ensure_ascii=True),flush=True)
    x,y,w,h=field;gray=cv2.cvtColor(image[y+5:y+h-5,x+6:x+w-6],cv2.COLOR_BGR2GRAY)
    ink=gray[gray<210];print('ink percentiles',np.percentile(ink,[5,10,20,50,90]).tolist(),flush=True)

if __name__=='__main__':main()
