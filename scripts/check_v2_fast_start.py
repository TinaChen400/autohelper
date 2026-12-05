"""Actual GPU OCR of retained unplayed task headers; no desktop input."""
import os,sys,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
def main():
 import cv2
 from types import SimpleNamespace
 from vision import Detector
 from v2_badge_reader import attach
 from v2_fast_start import try_start_view
 d=Detector();attach(d);results=[]
 for name in ('20261205_205421_024991','20261205_210825_420162'):
  image=cv2.imread(str(ROOT/'artifacts/conversation_auto'/name/'v2_page_00_top.png'))
  target=ROOT/'artifacts/v2_fast_start_gpu'/name;target.mkdir(parents=True,exist_ok=True)
  flow=SimpleNamespace(folder=target,identity=(),detector=d,grab=lambda hwnd:(image,),hwnd=1,log=lambda *a,**k:None)
  began=time.monotonic();view=try_start_view(flow);elapsed=time.monotonic()-began
  assert view is not None,'Known unplayed header failed fast path'
  assert flow.v2_scan_report['fast_start'] and not flow.v2_scan_report['bottom_reached']
  results.append({'identity':flow.v2_scan_report['identity'],'seconds':elapsed,'form_confirmation_deferred':True})
 result={'passed':True,'scope':'saved original pixels, actual CUDA OCR, no desktop input','cases':results,
  'source_sha256':hashlib.sha256((ROOT/'v2_fast_start.py').read_bytes()).hexdigest()}
 (ROOT/'artifacts/v2_fast_start_gpu_report.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
