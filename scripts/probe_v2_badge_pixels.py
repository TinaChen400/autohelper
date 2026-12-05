"""Saved-pixel GPU recognition diagnostics, no desktop control."""
import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
import cv2,numpy as np
from vision import Detector
def main():
 im=cv2.imread(str(ROOT/sys.argv[1]));d=Detector();marker=d.read_question_marker(im,fresh=True)
 print('native',marker,flush=True)
 from v2_badge_reader import attach
 attach(d);print('v2',d.read_question_marker(im,fresh=True),flush=True)
 from rating_reader import question_marker
 anchors=[q for q,t,s in d.last_marker_lines if question_marker([(q,t,s)])]
 if not anchors:raise SystemExit('no badge anchor')
 a,b=np.floor(np.concatenate(anchors).min(axis=0)).astype(int);c,e=np.ceil(np.concatenate(anchors).max(axis=0)).astype(int)
 crop=im[max(0,b-4):e+4,max(0,a-4):c+4]
 print('crop',crop.shape,'quad',a,b,c,e,flush=True)
 for scale in (.55,.6,.625,.65,.667,.7,.725,.75,.8):
  for variant,img in [('color',crop),('gray',cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY))]:
   pixels=cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
   print(scale,variant,d.ocr(pixels,use_det=False,use_cls=False)[0],flush=True)
if __name__=='__main__':main()
