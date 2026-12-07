"""Cold GPU label read followed by original-pixel hover/selected checks."""
import os,sys,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.update(AUTOHELPER_GPU_OCR='1',AUTOHELPER_WORKFLOW_V2='1')

def main():
 import cv2,numpy as np
 from vision import Detector
 from v2_form_reader import attach
 from rating_reader import dimensions_from_lines
 from v2_selection import refresh
 from v2_fill import bound_row
 folder=ROOT/'tests/fixtures/dec07_v2_hover_selection'
 began=time.monotonic();detector=Detector();attach(detector)
 try:
  image=cv2.imread(str(folder/'1_before_fill.png'))
  rows=dimensions_from_lines(detector.rating_lines(image),image.shape)
  assert len(rows)==1 and len(rows[0]['options'])==4
  gpu_seconds=time.monotonic()-began
 finally:detector.ocr.close()
 cases=[]
 for number,expected in [(1,None),(2,'Response B')]:
  a=cv2.imread(str(folder/f'{number}_before_fill.png'));b=cv2.imread(str(folder/f'{number}_v2_stop.png'))
  row=refresh(a,rows)[0];start=time.monotonic();actual=bound_row(b,(a,row))
  assert actual is not None and actual['selected']==expected
  assert bound_row(np.roll(b,20,axis=0),(a,row)) is None
  cases.append({'attempt':number,'selected':actual['selected'],'pixel_check_seconds':time.monotonic()-start})
 report={'passed':True,'gpu_label_read_seconds':gpu_seconds,'cases':cases,'desktop_input_sent':False,
  'scope':'saved original images, actual CUDA OCR, no real clicks or timing claims for online flow',
  'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
     ['v2_fill.py','v2_selection.py','v2_geometry.py','v2_form_reader.py','rating_reader.py']}}
 (ROOT/'artifacts/dec07_pixel_acceptance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps(report))
if __name__=='__main__':main()
