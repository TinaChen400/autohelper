"""Production selection/writer against a saved-pixel virtual form; no desktop."""
import json,random,sys,time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from vision import Detector
from rating_reader import read_rating_screen,refresh_selections,judgment_name
from remote_ratings import RatingController,judgments_for_form
from audio_lab.comparison_record import ComparisonRecord
from legacy_rationale import complete

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/nov24_b_timer_validation'

def main(folder=OUT,image_path=None,*,flow_options=None):
    OUT=Path(folder)
    total_started=time.monotonic();stage_started=total_started;timings={};skipped_waits=[]
    def mark(name):
        nonlocal stage_started
        now=time.monotonic();timings[name]=round(now-stage_started,6);stage_started=now
    image=cv2.imread(str(image_path or ROOT/'tests/fixtures/nov24_b_terminal_28.png'))
    detector=Detector();mark('load_image_and_detector')
    screen=read_rating_screen(detector,image);mark('recognize_form')
    assert screen['form_schema']['required_keys']==['overall']
    model=json.loads((OUT/'model_validation.json').read_text(encoding='utf-8'))
    record=ComparisonRecord(OUT)
    record.update(model={'state':'draft_ready','judgments':model['judgments']})
    row=screen['rows'][0]
    actions=[]
    milestones={}
    mark('load_model_result_and_record')
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',13)
    def draw_text(text,box,background,foreground):
        nonlocal image
        x,y,w,h=map(int,box)
        canvas=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));pen=ImageDraw.Draw(canvas)
        pen.rectangle((x+2,y+2,x+w-2,y+h-2),fill=background)
        pen.text((x+9,y+6),text,font=font,fill=foreground)
        image=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR)
    class Mouse:
        interference_count=0
        def click_box(self,box,shape,before_press=None,**kwargs):
            if before_press:before_press()
            cx=box[0]+box[2]/2;cy=box[1]+box[3]/2
            for name,text_box in row['options'].items():
                x,y,w,h=text_box
                if x-20<=cx<=x+w+20 and y-15<=cy<=y+h+15:
                    body=row['selection_evidence'][name]['button_box']
                    draw_text(name,body,(35,102,210) if name=='Response A' else (236,146,29),(255,255,255))
                    actions.append({'type':'choice','value':judgment_name(name)})
                    milestones['choice']=time.monotonic()
                    return
            actions.append({'type':'field_focus'})
        def type_ascii(self,text):
            milestones['type']=time.monotonic()
            # Virtual rendering is not another production OCR phase.
            field=flow.legacy_rationale_field['field']
            draw_text(text,field,(255,255,255),(35,35,35))
            actions.append({'type':'type','text':text})
        def wait(self,seconds):skipped_waits.append(seconds)
        def wait_observation(self,seconds):skipped_waits.append(seconds)
        def move(self,*args,**kwargs):pass
    flow=SimpleNamespace(audio_folder=OUT,detector=detector,comparison_record=record,
        mouse=Mouse(),rng=random.Random(24),snapshot=lambda:image.copy(),
        log=lambda *a,**kw:None,known_readings={},direct_result_fill=True)
    for key,value in (flow_options or {}).items():setattr(flow,key,value)
    expected=dict(json.loads((OUT/'session.json').read_text(encoding='utf-8'))['question_marker'])
    assert dict(detector.read_question_marker(image))==expected
    marker_points=np.concatenate([np.asarray(q) for q,t,s in detector.last_marker_lines])
    mx,my=np.floor(marker_points.min(axis=0)).astype(int)
    mr,mb=np.ceil(marker_points.max(axis=0)).astype(int)
    identity_pixels=image[my:mb,mx:mr].tobytes()
    mark('bind_current_question')
    def guard():
        # Production's normal before-press guard checks the established
        # identity/input revision; it does not re-OCR the header each time.
        assert image[my:mb,mx:mr].tobytes()==identity_pixels
    flow.guard_rating_action=guard
    from legacy_rationale import prepare_field
    prepare_field(flow,image,screen)
    mark('prepare_rationale_field')
    judgments=judgments_for_form(model['judgments'],screen['form_schema'],flow=flow)
    controller=RatingController(flow)
    mark('adapt_model_choice')
    selected=controller.apply_row(image.copy(),row,judgments,defer_verification=True)
    mark('dispatch_choice_virtual_input')
    current=refresh_selections(selected,[row])[0]
    assert current['selected']=='Response '+judgments['overall']['judgment']
    # Keep the native border/placeholder and production field discovery,
    # reason generation, before-press guard, keyboard payload and OCR readback.
    record.update(form_schema=screen['form_schema'],form_judgments=judgments)
    mark('read_selected_pixels_and_save_schema')
    _,result=complete(controller,selected,{**screen,'rows':[current]},judgments)
    mark('rationale_generate_focus_virtual_type_and_real_readback')
    saved=json.loads((OUT/'legacy_overall_rationale.json').read_text(encoding='utf-8'))
    assert saved['state']=='verified' and len(saved['text'])>=50
    assert sum(a['type']=='type' for a in actions)==1
    cv2.imwrite(str(OUT/'offline_filled_form.png'),image)
    report={'mode':'offline saved-pixel UI replay','real_model_audio':True,
        'production_selection':True,'production_rationale_writer':True,'real_ocr_readback':True,
        'winner':saved['winner'],'rationale':saved['text'],'rationale_verified':True,
        'choice_to_type_dispatch_seconds':round(milestones['type']-milestones['choice'],3),
        'timings_seconds':timings,'total_replay_seconds':round(time.monotonic()-total_started,6),
        'skipped_scheduled_wait_seconds':round(sum(skipped_waits),6),
        'keyboard_and_mouse_are_virtual':True,
        'actions':actions,'desktop_input_sent':False,'submitted':False}
    (OUT/'form_replay_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
