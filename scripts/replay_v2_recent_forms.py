"""Real CUDA OCR and V2 fill/writer on original forms; all inputs virtual."""
import os,sys,json,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.update(AUTOHELPER_GPU_OCR='1',AUTOHELPER_WORKFLOW_V2='1')
FORMS={
 '16453612':'tests/fixtures/dec05_v2_tie_selection/before_fill.png',
 '16453547':'artifacts/conversation_auto/20261205_202138_061987/before_fill.png',
 '16453691':'artifacts/conversation_auto/20261205_210224_116188/before_fill.png',
 '16453481':'artifacts/conversation_auto/20261205_212002_233634/before_fill.png',
 '16453790':'artifacts/conversation_auto/20261206_092506_794552/before_fill.png',
 '16454615':'tests/fixtures/dec06_v2_blank_outer_border/before_fill.png'}
def main():
 import cv2,numpy as np
 from PIL import Image,ImageDraw,ImageFont
 from types import SimpleNamespace
 from vision import Detector
 from v2_form_reader import attach
 from v2_form_binding import read
 from v2_fill import fill
 from v2_single_comparison import install,load
 from conversation_rationale import complete,locate
 from rating_reader import judgment_name,button_region
 batch=Path(sys.argv[1]);report=json.loads((batch/'report.json').read_text(encoding='utf-8'))
 detector=Detector();attach(detector);install();out=[]
 for case in report['cases']:
  source_folder=Path(case['folder'])
  folder=batch/'virtual_inputs'/case['identity']['prompt'];folder.mkdir(parents=True,exist_ok=True)
  # Keep virtual typing/submit records out of original online evidence.
  for item in source_folder.iterdir():
   if item.is_file() and item.suffix.lower() in ('.json','.wav'):shutil.copy2(item,folder/item.name)
  result=json.loads((folder/'conversation_review.json').read_text())
  approved=load(folder,result)
  if not approved:raise RuntimeError('Saved decision is unresolved or stale: '+str(folder))
  source=ROOT/FORMS[case['identity']['prompt']];image=cv2.imread(str(source));assert image is not None
  started=time.monotonic();screen=read(detector,image,recognized_type=True)
  assert screen['overall_only'] and screen['rationale_required'];screen['submit_enabled']=False
  from v2_selection import refresh
  screen['rows']=refresh(image,screen['rows'])
  row=screen['rows'][0];actions=[];identity=tuple(case['identity'].items())
  font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',13)
  def paint(text,box,bg,fg,inset=2):
   nonlocal image
   x,y,w,h=map(int,box);canvas=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));pen=ImageDraw.Draw(canvas)
   pen.rectangle((x+inset,y+inset,x+w-inset,y+h-inset),fill=bg);pen.text((x+9,y+6),text,font=font,fill=fg)
   image=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR)
  class Mouse:
   interference_count=0
   def click_box(self,box,shape,before_press=None,**kwargs):
    if before_press:before_press()
    cx,cy=box[0]+box[2]/2,box[1]+box[3]/2
    for label,textbox in row['options'].items():
     x,y,w,h=textbox
     if x-8<=cx<=x+w+8 and y-8<=cy<=y+h+8:
      body=row.get('selection_evidence',{}).get(label,{}).get('button_box') or button_region(image,textbox);assert body
      color=(35,102,210) if judgment_name(label)=='A' else (236,146,29) if judgment_name(label)=='B' else (205,205,205)
      visible='Conversation '+judgment_name(label) if judgment_name(label) in ('A','B') else label
      paint(visible,body,color,(255,255,255) if judgment_name(label) in ('A','B') else (35,35,35),inset=1)
      actions.append({'type':'choice','value':judgment_name(label)});return
    if cy>=screen['submit_boxes'][0][1]-15:actions.append({'type':'submit'});return
    actions.append({'type':'field_focus'})
   def type_ascii(self,text,**kwargs):
    field=locate(detector.ui_lines(image,max_aspect=120),image,detector);assert field
    paint(text,field,(255,255,255),(35,35,35));actions.append({'type':'type','text':text})
   def wait_observation(self,seconds):pass
   def move(self,*args,**kwargs):pass
  flow=SimpleNamespace(folder=folder,identity=identity,detector=detector,mouse=Mouse(),hwnd=1,
   grab=lambda hwnd:(image.copy(),),v2_enabled=True,status=lambda *a,**k:None,log=lambda *a,**k:None)
  path=folder/'overall_rationale.json'
  if path.exists():shutil.copy2(path,folder/'previous_offline_rationale.json');path.unlink()
  answer={'overall':approved['choice']}
  def before_ready(frame,current):
   return complete(flow,result,answer,frame,{**current,'submit_enabled':False})
  try:
   fill(detector,lambda:image.copy(),flow.mouse,(image.copy(),screen),answer,lambda:None,
    submit=True,before_ready=before_ready,diagnostics=folder)
  except Exception as exc:
   cv2.imwrite(str(folder/'offline_form_failure.png'),image)
   from v2_fill import current_row
   try:current=current_row(detector,image)
   except Exception as nested:current={'error':str(nested)}
   debug={'error':str(exc),'actions':actions,'current':current}
   (folder/'offline_form_failure.json').write_text(json.dumps(debug,ensure_ascii=False,default=lambda x:np.asarray(x).tolist(),indent=2),encoding='utf-8')
   raise
  assert sum(a['type']=='submit' for a in actions)==1
  assert [a['text'] for a in actions if a['type']=='type']==[approved['text']]
  cv2.imwrite(str(folder/'offline_filled_form.png'),image)
  out.append({'identity':case['identity'],'original_form':str(source),'choice':approved['choice'],
   'source_analysis_folder':str(source_folder),'isolated_virtual_folder':str(folder),
   'actions':actions,'seconds':time.monotonic()-started,'production_fill_and_rationale_writer':True,
   'desktop_input_sent':False,'physical_typing_wait_not_measured':True,'virtual_submit_count':1})
  (batch/'form_replays.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
  print(json.dumps(out[-1],ensure_ascii=False),flush=True)
if __name__=='__main__':main()
