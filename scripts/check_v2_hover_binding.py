"""Real CUDA OCR on both retained hover failures, including displaced denial."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
def main():
 import cv2,numpy as np
 from vision import Detector
 from v2_form_reader import attach
 from v2_fill import current_row
 from rating_reader import option_name
 from types import SimpleNamespace
 d=Detector();attach(d);cases=[]
 for name in ('20261205_202138_061987','20261205_203817_979937'):
  folder=ROOT/'artifacts/conversation_auto'/name
  before=cv2.imread(str(folder/'before_fill.png'));after=cv2.imread(str(folder/'v2_stop.png'))
  row=current_row(d,before);actual=current_row(d,after,(before,row))
  assert len(actual['options'])==4 and actual['selection_state']=='none'
  partial=[r for r in d.rating_lines(after) if option_name(r[1])!='Both Good']
  missing=SimpleNamespace(rating_lines=lambda image:partial)
  try:recovered=current_row(missing,after,(before,row))
  except RuntimeError:
   from rating_reader import button_region,dimensions_from_lines
   print('binding_debug',name,row,dimensions_from_lines(partial,after.shape),button_region(before,row['options']['Both Good']),button_region(after,row['options']['Both Good']),flush=True)
   raise
  assert recovered['options']['Both Good']==row['options']['Both Good']
  assert missing.v2_hover_binding_reused['same_control_pixels']
  cases.append({'attempt':name,'four_options':True,'selection':actual['selection_state'],'binding':getattr(d,'v2_hover_binding_reused',None)})
  d.v2_hover_binding_reused=None
  try:
   moved=current_row(d,np.roll(after,100,axis=0),(before,row))
   assert max(abs(a-b) for a,b in zip(moved['options']['Both Good'],row['options']['Both Good']))>8
  except RuntimeError:pass
  assert d.v2_hover_binding_reused is None,'Moved controls must not reuse old labels'
 report={'passed':True,'desktop_input_sent':False,'cases':cases,'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('v2_fill.py','v2_form_reader.py')}}
 (ROOT/'artifacts/v2_hover_binding_gpu_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
