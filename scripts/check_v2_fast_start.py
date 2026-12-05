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
 init=time.monotonic();d=Detector();attach(d);initialization=time.monotonic()-init;results=[]
 for name in ('20261205_205421_024991','20261205_210825_420162'):
  image=cv2.imread(str(ROOT/'artifacts/conversation_auto'/name/'v2_page_00_top.png'))
  target=ROOT/'artifacts/v2_fast_start_gpu'/name;target.mkdir(parents=True,exist_ok=True)
  flow=SimpleNamespace(folder=target,identity=(),detector=d,grab=lambda hwnd:(image,),hwnd=1,log=lambda *a,**k:None)
  began=time.monotonic();view=try_start_view(flow);elapsed=time.monotonic()-began
  assert view is not None,'Known unplayed header failed fast path'
  assert flow.v2_scan_report['fast_start'] and not flow.v2_scan_report['bottom_reached']
  from v2_gate_guard import validate
  from conversation_auto import start_listening_button
  flow.identity=tuple(flow.v2_scan_report['identity'].items())
  flow.mouse=SimpleNamespace(interference_count=0)
  _,lines,players=view;box=start_listening_button(lines,players,minimum_confidence=.6)
  guard=time.monotonic();assert validate(flow,image,box,players['A']),'Actual prepress gate rejected original header'
  gate_seconds=time.monotonic()-guard
  total=time.monotonic()-began
  startup=total+(initialization if not results else 0)
  assert startup<10,'Offline recognition plus initialization/prepress guard exceeded ten seconds'
  results.append({'identity':flow.v2_scan_report['identity'],'recognition_seconds':elapsed,
   'prepress_gate_seconds':gate_seconds,'through_virtual_start_dispatch_seconds':total,
   'including_detector_initialization_seconds':startup,
   'virtual_input_only':True,'form_confirmation_deferred':True})
 result={'passed':True,'scope':'saved original pixels, actual CUDA OCR and production prepress guard, virtual dispatch only; remote response not measured','detector_initialization_seconds':initialization,'cases':results,
  'source_sha256':hashlib.sha256((ROOT/'v2_fast_start.py').read_bytes()).hexdigest()}
 (ROOT/'artifacts/v2_fast_start_gpu_report.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
