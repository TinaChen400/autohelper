import json
from pathlib import Path

def main():
 import cv2,numpy as np
 from vision import Detector
 from playback import parse_timer
 image=cv2.imread('artifacts/conversation_video_audio/frames/frame_0047.59.jpg');crop=image[295:326,568:653]
 detector=Detector();valid=[]
 for threshold in (180,210,235):
  gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY);binary=cv2.threshold(gray,threshold,255,cv2.THRESH_BINARY)[1]
  for interpolation in (cv2.INTER_NEAREST,cv2.INTER_CUBIC):
   sample=cv2.resize(binary,None,fx=4,fy=4,interpolation=interpolation)
   rows,_=detector.ocr(sample,use_det=False,use_cls=False)
   print(threshold,interpolation,rows,flush=True)
if __name__=='__main__':main()
