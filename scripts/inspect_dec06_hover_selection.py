"""Diagnose tooltip damage on saved pixels, never send input."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.update(AUTOHELPER_GPU_OCR='1',AUTOHELPER_WORKFLOW_V2='1')
def main():
 import cv2
 from vision import Detector
 from v2_form_reader import attach
 from rating_reader import dimensions_from_lines
 d=Detector();attach(d)
 p=ROOT/'artifacts/conversation_auto/20261206_102106_919200'
 im=cv2.imread(str(p/'v2_stop.png'));lines=d.rating_lines(im)
 data={'lines':[(str(t),float(s)) for _,t,s in lines],'rows':dimensions_from_lines(lines,im.shape)}
 (p/'hover_diagnosis.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(data,ensure_ascii=False))
 from v2_form_binding import read
 from v2_fill import current_row
 from v2_selection import refresh
 previous=ROOT/'artifacts/conversation_auto/20261206_102628_484409'
 before=cv2.imread(str(previous/'before_fill.png'));after=cv2.imread(str(previous/'v2_stop.png'))
 reference=(before,refresh(before,read(d,before,recognized_type=True)['rows'])[0])
 current=current_row(d,after,reference)
 (previous/'selected_after_layout_diagnosis.json').write_text(json.dumps(current,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'selected_after_layout_change':current},ensure_ascii=False))
if __name__=='__main__':main()
