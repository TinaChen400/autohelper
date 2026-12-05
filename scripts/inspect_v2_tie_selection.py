"""Inspect real selected neutral controls with CUDA OCR, no desktop input."""
import os,sys,json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
def main():
 import cv2,numpy as np
 from vision import Detector
 from v2_form_reader import attach
 from rating_reader import dimensions_from_lines,refresh_selections,button_region,option_name as option_name_local
 from v2_selection import refresh as refresh_selections
 source=ROOT/'artifacts/conversation_auto/20261205_192933_403132'
 target=ROOT/'tests/fixtures/dec05_v2_tie_selection';target.mkdir(exist_ok=True)
 for name in ('v2_stop.png','before_fill.png'):
  if not (target/name).exists():shutil.copy2(source/name,target/name)
 d=Detector();attach(d);results=[]
 for name in ('v2_stop.png','before_fill.png'):
  image=cv2.imread(str(target/name));raw=d.rating_lines(image);rows=refresh_selections(image,dimensions_from_lines(raw,image.shape))
  info=[]
  direct=[]
  if name=='v2_stop.png':
   for q,t,s in raw:
    if t.startswith('Both') and option_name_local(t) is None:
     points=np.asarray(q);a,b=points.min(axis=0);c,e=points.max(axis=0)
     border=button_region(image,(int(a),int(b),int(c-a),int(e-b)))
     if border:
      x,y,w,h=border;crop=image[y+3:y+h-3,x+3:x+w-3]
      for scale in (1,2,3,4):
       values,_=d.ocr(cv2.resize(crop,None,fx=scale,fy=scale),use_det=False,use_cls=False)
       direct.append({'original':t,'scale':scale,'reads':values})
  for row in rows:
   pixels={}
   for label,box in row['options'].items():
    border=button_region(image,box);x,y,w,h=border or box
    hsv=cv2.cvtColor(image[y+3:y+h-3,x+3:x+w-3],cv2.COLOR_BGR2HSV)
    pixels[label]={'box':list(map(int,box)),'border':list(map(int,border)) if border else None,
      'median_v':float(np.median(hsv[:,:,2])),'median_s':float(np.median(hsv[:,:,1])),
      'gray_coverage':float(np.mean((hsv[:,:,1]<35)&(hsv[:,:,2]>=145)&(hsv[:,:,2]<250)))}
   info.append({'selection_state':row['selection_state'],'selected':row['selected'],'evidence':row['selection_evidence'],'pixels':pixels})
  results.append({'file':name,'rows':info,'recovery_debug':getattr(d,'v2_option_recovery_debug',None),'direct_reads':direct,'row_lines':[{'text':t,'score':float(s),'quad':np.asarray(q).tolist()} for q,t,s in raw if 880<np.asarray(q)[:,1].mean()<960],
     'sha256':hashlib.sha256((target/name).read_bytes()).hexdigest()})
 (ROOT/'artifacts/v2_tie_selection_inspection.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(results,ensure_ascii=False));return 0
if __name__=='__main__':raise SystemExit(main())
