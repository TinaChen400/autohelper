"""Real CUDA OCR replay of the live top-of-form navigation failure."""
import hashlib,json,os,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_GPU_OCR']='1'
def main():
 import cv2
 from vision import Detector
 from v2_form_reader import attach
 from v2_form_navigation import action
 from v2_form_binding import read,reuse_current
 from types import SimpleNamespace
 source=ROOT/'artifacts/conversation_auto/20261205_191318_422985'
 fixture=ROOT/'tests/fixtures/dec05_v2_form_navigation_native';fixture.mkdir(exist_ok=True)
 for old,new in [('v2_form_retry_1.png','after_capture_top.png'),('v2_page_bottom.png','complete_form.png')]:
  if not (fixture/new).exists():shutil.copy2(source/old,fixture/new)
 d=Detector();attach(d)
 top=cv2.imread(str(fixture/'after_capture_top.png'));lines=d.rating_lines(top)
 direction=action(lines,default=False)
 bottom=cv2.imread(str(fixture/'complete_form.png'));screen=read(d,bottom,recognized_type=True,scope='spoken_delivery')
 flow=SimpleNamespace(detector=d,folder=ROOT/'artifacts/v2_native_form_navigation_replay',log=lambda *a,**kw:None)
 flow.folder.mkdir(exist_ok=True)
 stale=reuse_current(flow,(bottom,screen),top,0)
 report={'passed':direction=='down' and [r['key'] for r in screen['rows']]==['overall'] and stale is None,
   'stale_form_after_header_rejected':stale is None,
   'desktop_input_sent':False,'gpu_required':True,'direction_on_actual_failed_top':direction,
   'actual_top_lines':[{'text':t,'score':float(s)} for q,t,s in lines],
   'actual_form_keys':[r['key'] for r in screen['rows']],
   'minimum_characters':screen.get('rationale_minimum_characters'),
   'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('v2_form_reader.py','v2_form_navigation.py','v2_form_binding.py','conversation_form_prefetch.py')},
   'fixture_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in fixture.glob('*.png')}}
 (ROOT/'artifacts/v2_native_form_navigation_replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False));return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
