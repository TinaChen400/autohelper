import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
if __name__=='__main__':
 from v2_capture import Capture
 from vision import Detector
 import cv2
 cap=Capture(int(sys.argv[1]))
 try:
  im,_=cap(int(sys.argv[1]));cv2.imwrite(str(ROOT/'artifacts/v2_actual_capture_probe.png'),im)
  d=Detector();marker=d.read_question_marker(im,fresh=True)
  print('capture_hwnd',cap.capture_hwnd,'shape',im.shape,'marker',marker)
  print('header',[(t,round(s,3)) for _,t,s in getattr(d,'last_marker_lines',[]) if any(c.isdigit() for c in t)])
 finally:cap.close()
