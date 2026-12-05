"""Actual retained form pixels through the GPU v2 form binding path."""
import sys,os,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
def main():
 import cv2
 from vision import Detector
 from v2_form_reader import attach
 from v2_form_binding import read
 rows=[]
 for name in ('form.png','compare_heading_above_view.png'):
  path=ROOT/'tests/fixtures/dec05_v2_long_rationale_label'/name
  image=cv2.imread(str(path));d=Detector();attach(d)
  try:screen=read(d,image,recognized_type=True,scope='spoken_delivery')
  except Exception:
   print(name,[(t,round(s,3)) for _,t,s in d.rating_lines(image)],flush=True)
   print('heading_reads',getattr(d,'v2_rationale_label_reads',None),flush=True)
   raise
  assert screen['overall_only'] and screen['rationale_required'] and screen['rationale_minimum_characters']==50
  assert len(screen['rows'])==1 and len(screen['rows'][0]['options'])==4 and len(screen['submit_boxes'])==1
  rows.append({'file':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
   'passed':True,'schema_basis':screen.get('v2_schema_basis','default_complete_form'),
   'keys':[r['key'] for r in screen['rows']],'option_count':len(screen['rows'][0]['options']),
   'minimum':screen['rationale_minimum_characters'],'desktop_input_sent':False})
 result={'passed':True,'scope':'real saved-pixel CUDA OCR, no desktop input','cases':rows,
   'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('v2_form_reader.py','v2_form_binding.py')}}
 (ROOT/'artifacts/v2_form_incident_gpu_receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
