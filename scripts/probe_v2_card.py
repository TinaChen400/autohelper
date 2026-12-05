import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
if __name__=='__main__':
 import cv2,numpy as np
 from vision import Detector
 from conversation_overall_card import closed_cards,read_complete_card
 image=cv2.imread(str(ROOT/'tests/fixtures/dec03_complete_overall_card/form.png'))
 if image is None:
  image=cv2.imread(str(ROOT/'tests/fixtures/dec03_complete_overall_card/before_fill.png'))
 d=Detector();boxes=closed_cards(image);print('boxes',boxes,flush=True)
 for x,y,w,h in boxes:
  crop=image[max(0,y-6):,max(0,x-6):min(image.shape[1],x+w+6)]
  rows=d.ui_lines(cv2.resize(crop,None,fx=2,fy=2),max_aspect=120)
  print(json.dumps([(t,s) for _,t,s in rows],ensure_ascii=False),flush=True)
 print('card',read_complete_card(d,image),flush=True)
