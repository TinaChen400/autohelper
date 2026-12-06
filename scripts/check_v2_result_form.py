"""Cold CUDA OCR on original header/form pixels; navigation is virtual."""
import os,sys,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.update(AUTOHELPER_GPU_OCR='1',AUTOHELPER_WORKFLOW_V2='1')
def main():
 import cv2,numpy as np
 from types import SimpleNamespace
 from unittest.mock import Mock
 from vision import Detector
 from v2_form_reader import attach
 from v2_result_form import header_view
 from v2_form_binding import reuse_current
 from rating_reader import question_marker
 results=[]
 for name in ('20261206_104056_466427','20261206_101132_312022','20261206_091448_696568'):
  source=ROOT/'artifacts/conversation_auto'/name
  initial=json.loads((source/'v2_initial_observation.json').read_text(encoding='utf-8'))
  identity=tuple(initial['identity']);old=cv2.imread(str(source/'v2_page_00_top.png'))
  formpath=source/'v2_actual_form.png'
  if not formpath.exists():formpath=source/'v2_page_bottom.png'
  form=cv2.imread(str(formpath));assert old is not None and form is not None
  lines=[(np.array(r['box']),r['text'],r['score']) for r in initial['lines']]
  proof=[r for r in lines if question_marker([r])];assert proof
  points=np.concatenate([q for q,_,_ in proof]);x,y=points.min(axis=0).astype(int);r,b=points.max(axis=0).astype(int)
  # Actual known schema, no coordinate reuse. Each returned frame is reread.
  previous={'overall_only':True,'rationale_required':True,'preference_scope':'spoken_delivery',
    'rows':[{'key':'overall','options':{n:(0,0,1,1) for n in ('Response A','Response B','Both Good','Both Bad')}}]}
  d=Detector();attach(d);frame=old;actions=[];logs=[]
  target=ROOT/'artifacts/dec06_result_form_gpu'/name;target.mkdir(parents=True,exist_ok=True)
  def scroll(image,**kwargs):
   nonlocal frame
   actions.append(kwargs);frame=form
  flow=SimpleNamespace(identity=identity,mouse=Mock(),detector=d,log=lambda event,**kw:logs.append({'event':event,**kw}),
   hwnd=1,folder=target,v2_result_handoff=True,grab=lambda hwnd:(frame.copy(),),scroll_page=scroll,
   v2_verified_form_scroll={'identity':dict(identity),'notches':6},
   v2_fast_identity_reference={'identity':identity,'shape':old.shape,'box':(x,y,r,b),'pixels':old[y:b,x:r].copy(),'lines':proof})
  began=time.monotonic();flow.v2_result_handoff_at=began
  actual=header_view(flow);assert actual is not None
  result=reuse_current(flow,(form,previous),actual[0],began)
  elapsed=time.monotonic()-began
  assert result and result[1]['overall_only'] and len(result[1]['rows'][0]['options'])==4
  assert actions==[{'down':True,'notches':6}]
  results.append({'identity':dict(identity),'cold_gpu_header_and_form_seconds':elapsed,'virtual_navigation_only':True,
    'actual_remote_navigation_not_measured':True,'logs':logs,'source':str(source),'form_image':str(formpath),
    'form_sha256':hashlib.sha256(formpath.read_bytes()).hexdigest()})
  d.ocr.close()
 report={'passed':all(r['cold_gpu_header_and_form_seconds']<10 for r in results),'cases':results,
         'scope':'real original pixels and CUDA OCR; no desktop inputs, no remote response time'}
 (ROOT/'artifacts/dec06_result_form_gpu_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False))
 return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
