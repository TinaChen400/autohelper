"""Real CUDA OCR of the failed B transition; virtual wait only, no input."""
import os,sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
def main():
 import cv2
 from types import SimpleNamespace
 from unittest.mock import Mock,patch
 from vision import Detector
 from v2_badge_reader import attach
 from v2_layout import read_view
 from v2_autoplay import wait_for_b
 folder=ROOT/'tests/fixtures/dec06_v2_b_autoplay'
 d=Detector();attach(d);ident=tuple(json.loads((folder/'identity.json').read_text()));frames=[]
 for name in ['B_zero.png','B_autoplay.png']:
  image=cv2.imread(str(folder/name));assert image is not None
  flow=SimpleNamespace(identity=ident,detector=d,grab=lambda hwnd:(image,),hwnd=1)
  began=time.monotonic();view=read_view(flow);b=view[2]['B']
  frames.append({'image':name,'B':b,'gpu_ocr_seconds':time.monotonic()-began})
 assert frames[0]['B']['timer'][0]==0 and frames[0]['B']['control']=='play b'
 assert frames[1]['B']['control']=='pause' and 0<frames[1]['B']['timer'][0]<10
 mouse=SimpleNamespace(check=Mock(),wait_observation=Mock(),interference_count=0)
 flow=SimpleNamespace(identity=ident,mouse=mouse,capture=SimpleNamespace(poll=lambda:None),log=Mock(),
  find_visible_player=Mock(side_effect=[(None,f['B']) for f in frames]))
 with patch('v2_autoplay.time.monotonic',side_effect=[100,100,104.65]):b,origin=wait_for_b(flow)
 assert origin['current']==0 and b['control']=='pause'
 import hashlib
 report={'passed':True,'scope':'original failure pixels, actual CUDA OCR; virtual time from retained event timestamps, no desktop input',
  'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['v2_autoplay.py','conversation_v2.py']},
  'identity':dict(ident),'frames':frames,'origin':origin,'button_input_sent':flow.log.call_args.kwargs['button_input_sent']}
 (ROOT/'artifacts/dec06_v2_autoplay_replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
