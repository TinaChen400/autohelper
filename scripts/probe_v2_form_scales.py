"""Saved-frame GPU scale comparison, no desktop input."""
import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
def main():
 import cv2
 from vision import Detector
 d=Detector();image=cv2.imread(str(ROOT/sys.argv[1]))
 for scale in (1,.667,.75,.5):
  im=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
  lines=d.ui_lines(im,max_aspect=120)
  print(scale,[(t,round(s,3)) for _,t,s in lines if any(x in t.lower() for x in ('prefer','rationale','min','conversation','good','bad','ratings'))],flush=True)
if __name__=='__main__':main()
