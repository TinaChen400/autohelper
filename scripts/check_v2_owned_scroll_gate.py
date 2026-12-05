import os,sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()));os.environ['AUTOHELPER_GPU_OCR']='1'
if __name__=='__main__':
 import cv2
 from types import SimpleNamespace
 from vision import Detector
 from v2_badge_reader import attach
 from conversation_auto import player_rows,start_listening_button
 from v2_gate_guard import validate
 d=Detector();attach(d);im=cv2.imread('artifacts/conversation_auto/20261205_115401_275022/v2_stop.png')
 lines=d.ui_lines(im,max_aspect=120);players=player_rows(lines,im);gate=start_listening_button(lines,players,minimum_confidence=.6)
 f=SimpleNamespace(detector=d,identity=(('prompt','16453612'),('run','34150')),mouse=SimpleNamespace(interference_count=0),log=lambda *a,**k:print(a,k,flush=True))
 print('gate',gate,'A',players.get('A'),flush=True)
 valid=validate(f,im,gate,players['A'],{'identity':dict(f.identity),'epoch':0,'total':59,'started':time.monotonic()})
 print('valid',valid,flush=True)
 raise SystemExit(0 if valid else 1)
