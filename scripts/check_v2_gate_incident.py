"""Real saved-frame CUDA gate validation; no desktop input."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
if __name__=='__main__':
 import cv2
 from types import SimpleNamespace
 from vision import Detector
 from conversation_auto import player_rows,start_listening_button
 from rating_reader import question_marker
 from v2_gate_guard import validate
 path=ROOT/'artifacts/conversation_auto/20261205_093236_778450/v2_page_00_top.png'
 image=cv2.imread(str(path));detector=Detector();lines=detector.ui_lines(image,max_aspect=120);players=player_rows(lines,image)
 identity=detector.read_question_marker(image,fresh=True)
 box=start_listening_button(lines,players)
 flow=SimpleNamespace(detector=detector,identity=identity,log=lambda *a,**k:None)
 ok=bool(box and players.get('A') and validate(flow,image,box,players['A']))
 print(json.dumps({'passed':ok,'identity':identity,'gate':box,'player':players.get('A')},default=str))
 raise SystemExit(0 if ok else 1)
