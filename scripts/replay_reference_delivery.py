"""Production five-level form writer on saved pixels, virtual input only."""
import json
import random
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def main(folder,image_path,result=None,variant=None):
    from reference_delivery import fill,read_form,VARIANT
    from vision import Detector
    from audio_lab.comparison_record import ComparisonRecord
    from unittest.mock import patch
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    image=cv2.imread(str(image_path));detector=Detector()
    variant=variant or VARIANT
    screen=read_form(detector,image,variant)
    if screen is None:raise RuntimeError('Saved five-level form not recognized')
    row=screen['rows'][0];field=screen['field'];actions=[]
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',15)
    def paint(text,box,bg,fg):
        nonlocal image
        canvas=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(canvas)
        x,y,w,h=map(int,box)
        draw.rectangle((x+2,y+2,x+w-2,y+h-2),fill=bg)
        draw.text((x+8,y+6),text,font=font,fill=fg)
        image=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR)
    class Mouse:
        interference_count=0
        fast_reason_typing=False
        def click_box(self,box,shape,before_press=None,**kwargs):
            if before_press:before_press()
            cx,cy=box[0]+box[2]/2,box[1]+box[3]/2
            for name,(x,y,w,h) in row['options'].items():
                if x<=cx<=x+w and y<=cy<=y+h:
                    paint(name,row['selection_evidence'][name].get('button_box',(x-3,y-3,w+6,h+6)),
                          (35,102,210),(255,255,255))
                    actions.append({'type':'choice','value':name});return
            actions.append({'type':'field_focus'})
        def type_ascii(self,text):
            assert self.fast_reason_typing is False
            paint(text,field,(255,255,255),(35,35,35))
            actions.append({'type':'type','text':text})
        def wait(self,*args):pass
        def wait_observation(self,*args):pass
        def check(self):pass
        def move(self,*args,**kwargs):pass
        def scroll(self,*args,**kwargs):raise AssertionError('Unexpected page recovery')
    done=threading.Event();done.set()
    record=ComparisonRecord(folder)
    flow=SimpleNamespace(audio_folder=folder,detector=detector,comparison_record=record,
        mouse=Mouse(),rng=random.Random(2),snapshot=lambda:image.copy(),
        analysis_done=done,quiet_players=lambda:None,ensure_rating_identity=lambda:None,
        guard_rating_action=lambda:None,status=lambda text:None,log=lambda *a,**kw:None,
        auto_submit=False,known_readings={},direct_result_fill=True,submit_without_rating_recheck=True,
        settings=SimpleNamespace(max_scrolls=2))
    flow.five_level_task=variant
    if result is None:
        from reference_delivery import load_result
        result=load_result(folder)
        fill(flow)
    else:
        # Protocol tests inject declared synthetic evidence; never called a
        # real audio/model validation. Actual case replays load bound results.
        with patch('reference_delivery.load_result',return_value=result):fill(flow)
    assert [a['type'] for a in actions]==['choice','field_focus','type']
    saved=json.loads((folder/'reference_delivery_fill.json').read_text(encoding='utf-8'))
    assert saved['state']=='verified' and saved['choice']==result['choice']
    cv2.imwrite(str(folder/'offline_filled_form.png'),image)
    report={'passed':True,'scope':'real saved pixels, production writer, virtual mouse/keyboard',
            'fresh_audio_inference':result.get('fresh_audio_inference',False),
            'choice':result['choice'],'rationale':saved['text'],'actions':actions,
            'desktop_input_sent':False,'submitted':False}
    (folder/'reference_delivery_replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2])
