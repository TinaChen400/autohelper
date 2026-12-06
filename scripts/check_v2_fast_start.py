"""Actual GPU OCR of retained Start and Play-state headers; no desktop input."""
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
 cases=[
  ('20261205_205421_024991','v2_page_00_top.png','start_listening'),
  ('20261205_210825_420162','v2_page_00_top.png','start_listening'),
  ('20261206_091448_696568','v2_page_00_top.png','play_controls'),
  ('20261206_092506_794552','v2_recovery_current_top.png','play_controls')]
 if '--play-first' in sys.argv:cases=cases[2:]+cases[:2]
 for name,picture,expected in cases:
  image=cv2.imread(str(ROOT/'artifacts/conversation_auto'/name/picture))
  target=ROOT/'artifacts/v2_fast_start_gpu'/name;target.mkdir(parents=True,exist_ok=True)
  flow=SimpleNamespace(folder=target,identity=(),detector=d,grab=lambda hwnd:(image,),hwnd=1,log=lambda *a,**k:None)
  began=time.monotonic();view=try_start_view(flow);elapsed=time.monotonic()-began
  assert view is not None,'Known unplayed header failed fast path'
  assert flow.v2_scan_report['fast_start'] and not flow.v2_scan_report['bottom_reached']
  assert flow.v2_scan_report['entry_kind']==expected
  from v2_gate_guard import validate
  from conversation_auto import start_listening_button
  flow.identity=tuple(flow.v2_scan_report['identity'].items())
  flow.mouse=SimpleNamespace(interference_count=0)
  _,lines,players=view;box=start_listening_button(lines,players,minimum_confidence=.6)
  guard=time.monotonic()
  if box is not None:assert validate(flow,image,box,players['A']),'Actual prepress gate rejected original header'
  else:
   from v2_gate_guard import same_control
   controls=[]
   for n in 'AB':
    ok=same_control(flow,image,players[n]);controls.append({'player':n,'passed':ok,**d.v2_same_control_debug})
   (target/'play_gate_checks.json').write_text(json.dumps(controls,indent=2))
   assert all(c['passed'] for c in controls),'Actual Play/Resume controls changed'
  gate_seconds=time.monotonic()-guard
  total=time.monotonic()-began
  startup=total+(initialization if not results else 0)
  assert startup<10,'Offline recognition plus initialization/prepress guard exceeded ten seconds'
  results.append({'identity':flow.v2_scan_report['identity'],'recognition_seconds':elapsed,
   'entry_kind':expected,'observed_states':flow.v2_scan_report['observed_player_states'],
   'prepress_gate_seconds':gate_seconds,'through_virtual_start_dispatch_seconds':total,
   'including_detector_initialization_seconds':startup,
   'virtual_input_only':True,'form_confirmation_deferred':True})
 result={'passed':True,'scope':'saved original pixels, actual CUDA OCR and production prepress guard, virtual dispatch only; remote response not measured','detector_initialization_seconds':initialization,'cases':results,
  'source_sha256':hashlib.sha256((ROOT/'v2_fast_start.py').read_bytes()).hexdigest()}
 output=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'artifacts/v2_fast_start_gpu_report.json')
 output.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
