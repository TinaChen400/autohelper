import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
def main():
 import cv2,numpy as np
 from vision import Detector
 from conversation_form import checked_screen
 from scripts.benchmark_scroll_tracking import scroll
 im=cv2.imread('artifacts/abt_nov5_video/ref_380.png');s=checked_screen(Detector(),im,keys=('speaker',));print(s['rows'],flush=True);r=s['rows'][0]
 import json
 Path('artifacts/real_archive_acceptance/reference_form_screen.json').write_text(json.dumps(s,default=lambda x:x.tolist()),encoding='utf-8')
 print('submits',s['submit_boxes'],flush=True)
 from conversation_form_tracking import relocate
 from conversation_form import check_bound
 from rating_reader import refresh_selections,submit_enabled
 def trace(frame,event,arg):
  if frame.f_code.co_name=='relocate' and event=='return':print('relocate_return_line',frame.f_lineno,'accepted',arg is not None,'shifts',frame.f_locals.get('shifts'),flush=True)
  return trace
 sys.settrace(trace);shifted=scroll(im,47);moved=relocate((im,s),shifted);sys.settrace(None)
 if moved is not None:
  current={**moved[0][1],'rows':refresh_selections(shifted,moved[0][1]['rows']),'submit_enabled':submit_enabled(shifted,moved[0][1]['submit_boxes'])}
  try:check_bound(moved[0],shifted,current);print('guard passed',flush=True)
  except Exception as e:print('guard failed',str(e),flush=True)
 a=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(scroll(im,47),cv2.COLOR_BGR2GRAY);H,W=a.shape
 for name,box in [('label',r['label_box'])]+list(r['options'].items()):
  x,y,w,h=map(int,box);patch=a[y:y+h,x:x+w];left=max(0,x-4);right=min(W,x+w+4);scores=cv2.matchTemplate(b[round(H*.115):H-40,left:right],patch,cv2.TM_CCOEFF_NORMED);_,peak,_,pt=cv2.minMaxLoc(scores);px,py=pt;other=scores.copy();other[max(0,py-h):py+h+1,max(0,px-w):px+w+1]=-1;print(name,box,'peak',peak,'alt',other.max(),'dy',round(H*.115)+py-y,flush=True)
if __name__=='__main__':main()
