import os,sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()));os.environ['AUTOHELPER_GPU_OCR']='1'
if __name__=='__main__':
 import cv2
 from vision import Detector
 from conversation_auto import player_rows
 from v2_player_reader import read
 d=Detector();root=Path('artifacts/conversation_auto/20261205_120235_263872')
 im=cv2.imread(str(root/'v2_A_start_2.png'));p=player_rows(d.ui_lines(im,max_aspect=120),im).get('A');print('anchor',p,flush=True)
 failed=cv2.imread(str(root/'v2_A_local_read_failed.png'));result=read(d,failed,p);print('actual',result,'raw',d.v2_player_readings,flush=True)
 if result is None or result['timer']!=(28,59):raise SystemExit(1)
