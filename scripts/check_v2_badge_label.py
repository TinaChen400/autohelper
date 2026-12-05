import os,sys,cv2
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
if __name__=='__main__':
 from vision import Detector
 from v2_badge_reader import attach
 ok=True
 for name in ('badge_rrompt.png','codec_softened.png'):
  im=cv2.imread(str(ROOT/'tests/fixtures/dec05_v2_identity_codec'/name));d=Detector();attach(d)
  marker=d.read_question_marker(im,fresh=True);print(name,'marker',marker)
  ok=ok and dict(marker)=={'prompt':'16454186','run':'34150'}
 raise SystemExit(0 if ok else 1)
