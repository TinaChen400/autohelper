"""Read a saved form with actual GPU OCR; no desktop input."""
import sys,os,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
def main():
 import cv2
 from vision import Detector
 from rating_reader import read_rating_screen
 from conversation_form import checked_screen
 from v2_form_reader import attach
 image=cv2.imread(str(ROOT/sys.argv[1]));d=Detector();attach(d);lines=d.rating_lines(image)
 print('lines',[(t,round(s,3)) for _,t,s in lines],flush=True)
 import numpy as np
 for q,t,s in lines:
  if t.lower().startswith('rationale'):
   a,b=np.asarray(q).min(axis=0).astype(int);c,e=np.asarray(q).max(axis=0).astype(int)
   crop=image[max(0,b-4):e+4,max(0,a-4):c+4]
   for scale in (1,2,3):
    for kind,part in [(str(f),crop[:,int(crop.shape[1]*f):]) for f in (0,.4,.5,.6)]:
     print('heading',scale,kind,d.ocr(cv2.resize(part,None,fx=scale,fy=scale),use_det=False,use_cls=False)[0],flush=True)
 try:
  screen=checked_screen(d,image);print('checked',json.dumps(screen,ensure_ascii=False,default=str),flush=True)
 except Exception as exc:print('error',type(exc).__name__,str(exc),flush=True)
 screen=read_rating_screen(d,image)
 print('screen',json.dumps(screen,ensure_ascii=False,default=str),flush=True)
if __name__=='__main__':main()
