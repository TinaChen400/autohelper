"""Real saved pixels + bound model result, virtual choice/typing only."""
import argparse,json,random,shutil,sys,time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main(source,image_path,output):
    from vision import Detector
    from conversation_form import checked_screen,fill_and_submit,apply_listening_review
    from conversation_rationale import complete,locate
    from audio_lab.overall_delivery_review import load_review
    from human_mouse import english_typing_plan
    from rating_reader import judgment_name
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=True)
    for name in ('A.wav','B.wav','identity.json','direct_audio_sections.json','phrase_interruption_check.json',
                 'paired_audio_tie_check.json','overall_delivery_review.json','conversation_review.json'):
        if (source/name).exists():shutil.copy2(source/name,output/name)
    result=json.loads((output/'conversation_review.json').read_text(encoding='utf-8'))
    review=load_review(output,result)
    if review is None:raise RuntimeError('Bound listening result is not loadable')
    result,answers=apply_listening_review(result,{},review)
    image=cv2.imread(str(image_path));detector=Detector();began=time.monotonic()
    screen=checked_screen(detector,image)
    field=locate(detector.ui_lines(image,max_aspect=120),image,detector)
    if field is None:raise RuntimeError('Saved rationale field not located')
    row=screen['rows'][0];actions=[];virtual_typing_seconds=[]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',15)
    def paint(text,box,bg,fg):
        nonlocal image
        canvas=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));pen=ImageDraw.Draw(canvas)
        x,y,w,h=map(int,box);pen.rectangle((x+2,y+2,x+w-2,y+h-2),fill=bg)
        pen.text((x+9,y+7),text,font=font,fill=fg)
        image=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR)
    class Mouse:
        interference_count=0
        fast_reason_typing=False
        def click_box(self,box,shape,before_press=None,**kwargs):
            if before_press:before_press()
            cx,cy=box[0]+box[2]/2,box[1]+box[3]/2
            for name,(x,y,w,h) in row['options'].items():
                if x<=cx<=x+w and y<=cy<=y+h:
                    body=row['selection_evidence'][name].get('button_box',(x-3,y-3,w+6,h+6))
                    paint(name,body,(35,102,210),(255,255,255))
                    actions.append({'type':'choice','value':judgment_name(name)});return
            actions.append({'type':'field_focus'})
        def type_ascii(self,text,**kwargs):
            if kwargs:raise AssertionError('Unexpected replacement of saved user text')
            lead,plan=english_typing_plan(text,random.Random(24))
            virtual_typing_seconds.append(lead+sum(a+b for a,b in plan))
            paint(text,field,(255,255,255),(35,35,35));actions.append({'type':'type','text':text})
        def wait(self,*a):pass
        def wait_observation(self,*a):pass
        def check(self):return False
        def move(self,*a,**k):pass
    mouse=Mouse()
    identity=json.loads((output/'identity.json').read_text(encoding='utf-8'))
    flow=SimpleNamespace(folder=output,identity=identity,detector=detector,mouse=mouse,hwnd=0,
                         grab=lambda _:(image.copy(),None),status=lambda _:None,agent_assisted_submit=False)
    before_submit=Mock(side_effect=AssertionError('Submission is forbidden'))
    fill_and_submit(detector,lambda:image.copy(),mouse,(image.copy(),screen),answers,before_submit,
                    submit=False,fast=True,before_ready=lambda frame,current:complete(flow,result,answers,frame,current))
    saved=json.loads((output/'overall_rationale.json').read_text(encoding='utf-8'))
    if saved['state']!='filled_verified':raise RuntimeError('Rationale readback not verified')
    cv2.imwrite(str(output/'offline_filled_form.png'),image)
    report={'scope':'production result load -> saved-pixel form -> production rationale -> real OCR readback',
            'question_identity':identity,'choice':answers['overall'],'rationale':saved['text'],
            'rationale_readback_verified':True,'actions':actions,'wall_seconds':time.monotonic()-began,
            'unexecuted_physical_typing_plan_seconds':sum(virtual_typing_seconds),
            'virtual_input':True,'desktop_input_sent':False,'submitted':False}
    (output/'replay_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('image');parser.add_argument('output')
    args=parser.parse_args();print(json.dumps(main(args.source,args.image,args.output),ensure_ascii=True))
