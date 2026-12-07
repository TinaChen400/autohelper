import os,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.update(AUTOHELPER_WORKFLOW_V2='1',AUTOHELPER_GPU_OCR='1')
def main():
 import cv2
 from vision import Detector
 from v2_form_binding import read
 from v2_fill import current_row
 p=Path('tests/fixtures/dec07_v2_selected_form_context');d=Detector()
 a=cv2.imread(str(p/'before_fill.png'));b=cv2.imread(str(p/'selected_B.png'))
 s=read(d,a,recognized_type=True);t=time.monotonic();row=current_row(d,b,(a,s['rows'][0]))
 out={'identity':[['prompt','16454565'],['run','35387']],'selected':row['selected'],'seconds':time.monotonic()-t,'desktop_input_sent':False,'gpu_ocr':True}
 Path('artifacts/dec07_selected_form_context.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
