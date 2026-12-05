import sys,os,cv2,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path.cwd()));os.environ['AUTOHELPER_GPU_OCR']='1'
from vision import Detector
from rating_reader import question_marker
if __name__=='__main__':
 d=Detector();im=cv2.imread('artifacts/conversation_auto/20261205_114031_453857/v2_stop.png');print('native',d.read_question_marker(im,fresh=True));print(d.last_marker_lines)
 qs=[np.asarray(q) for q,t,s in d.last_marker_lines if question_marker([(q,t,s)])]
 p=np.concatenate(qs);a,b=p.min(0).astype(int)-4;c,e=p.max(0).astype(int)+4;crop=im[b:e,a:c]
 print('crop',crop.shape)
 for left in (0,20,35,42):
  part=crop[:,left:]
  print("tight",left,d.ocr(part,use_det=True,use_cls=False)[0],flush=True)
 for gray in (False,True):
  x=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if gray else crop
  for scale in (.7,.9,1,1.25,1.5,2,3):
   r,_=d.ocr(cv2.resize(x,None,fx=scale,fy=scale),use_det=False,use_cls=False);print(gray,scale,r,flush=True)
 from isolated_ocr import shared_ocr
 shared_ocr().close()
