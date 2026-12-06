"""Offline original-pixel diagnosis, no desktop input."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.update(AUTOHELPER_GPU_OCR='1',AUTOHELPER_WORKFLOW_V2='1')
import cv2
from vision import Detector
from v2_form_reader import attach
from v2_form_binding import read
from v2_selection import refresh
def main():
 folder=ROOT/'artifacts/conversation_auto/20261206_101132_312022'
 d=Detector();attach(d);out=[]
 for name in ('before_fill.png','v2_stop.png'):
  image=cv2.imread(str(folder/name));screen=read(d,image,recognized_type=True)
  rows=refresh(image,screen['rows']);out.append({'image':name,'rows':rows})
 (folder/'blank_selection_diagnosis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
 for row in out:print(json.dumps(row,ensure_ascii=False))
if __name__=='__main__':main()
