"""Replay actual pre-click hover pixels through CUDA OCR; no desktop input."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
def main():
 import cv2,numpy as np
 from vision import Detector
 from v2_form_reader import attach
 from rating_reader import dimensions_from_lines
 d=Detector();attach(d);im=cv2.imread(str(ROOT/'artifacts/conversation_auto/20261205_202138_061987/v2_stop.png'))
 lines=d.rating_lines(im)
 report={'rows':dimensions_from_lines(lines,im.shape),'lines':[{'text':t,'score':float(s),'quad':np.asarray(q).tolist()} for q,t,s in lines if 890<np.asarray(q)[:,1].mean()<980],'debug':getattr(d,'v2_option_recovery_debug',None)}
 (ROOT/'artifacts/v2_hover_choice_diagnosis.json').write_text(json.dumps(report,indent=2,default=lambda x:int(x)))
 print(json.dumps(report,default=lambda x:int(x)))
if __name__=='__main__':main()
