"""Stateful offline renderer: archived A/B page, synthetic control/timer pixels.

Input events only modify this object's state. Production discovery, timer OCR,
click guards, reset and start logic run unchanged against the rendered pixels.
"""
import json,time,threading
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from conversation_auto import ConversationAuto


class PlayerPanel(ConversationAuto):
    def __init__(self,root,folder,identity,detector,log,stage,mode):
        self.folder=Path(folder);self.hwnd=0;self.identity=identity;self.detector=detector
        self.log=log;self.stage=stage;self.mode=mode;self.current_capture_folder=None
        self.event=threading.Event();self.replay_interrupted=False;self.replay_revision=None
        self.base=cv2.imread(str(Path(root)/'tests/fixtures/nov11_conversation_identity.png'))
        self.base[200:244,1470:1910]=255
        cv2.putText(self.base,'Prompt #'+dict(identity)['prompt']+' Run #'+dict(identity)['run'],
            (1475,225),cv2.FONT_HERSHEY_SIMPLEX,.4,(60,60,60),1,cv2.LINE_AA)
        self.states={n:{'position':0.,'start':None,'total':16 if n=='A' else 17} for n in ('A','B')}
        self.grab=lambda h:(self.picture(),None)
        self.activity_glide=lambda *a:None;self.status=lambda s:log('player_status',text=s)
        self.same_identity_pixels=lambda im:np.array_equal(im[200:244,1470:1910],self.base[200:244,1470:1910])
        self.scroll_page=lambda *a,**k:None
        def click(box,shape,before_press=None,quick=False):
            if before_press:before_press()
            if self.mode=='old_serial':quick=False
            time.sleep(.03 if quick else .22)
            x,y=box[0]+box[2]/2,box[1]+box[3]/2
            for name,button_y,bar_y in (('A',468,434),('B',860,826)):
                s=self.states[name]
                if 630<=x<=750 and button_y-10<=y<=button_y+40:
                    p=self.position(name)
                    if s['start'] is None:
                        s['position']=0. if p>=s['total'] else p;s['start']=time.monotonic()
                        action='play'
                    else:s['position']=p;s['start']=None;action='pause'
                    log('player_click',player=name,action=action,quick=quick);time.sleep(.08);return
                if 635<=x<=1430 and bar_y-8<=y<=bar_y+25:
                    s['position']=0.;s['start']=None
                    log('player_click',player=name,action='seek_zero',quick=quick);time.sleep(.08);return
            raise AssertionError('Offline player click missed actual rendered control: '+str((x,y)))
        self.mouse=SimpleNamespace(check=lambda:False,check_context=lambda **kw:None,
            move=lambda *a,**k:None,wait=time.sleep,wait_observation=time.sleep,click_box=click,interference_count=0)

    def position(self,name):
        s=self.states[name]
        p=min(s['total'],s['position']+(time.monotonic()-s['start'] if s['start'] is not None else 0))
        if p>=s['total']:s['position']=p;s['start']=None
        return p

    def picture(self):
        image=self.base.copy()
        for name,y in (('A',468),('B',860)):
            p=int(self.position(name));s=self.states[name]
            image[y-3:y+34,640:960]=255
            cv2.rectangle(image,(647,y),(722,y+28),(24,24,36),-1)
            label='Pause' if s['start'] is not None else 'Play '+name
            cv2.putText(image,label,(652,y+19),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
            timer=f'{p//60}:{p%60:02d} / {s["total"]//60}:{s["total"]%60:02d}'
            cv2.putText(image,timer,(731,y+19),cv2.FONT_HERSHEY_SIMPLEX,.45,(60,60,60),1,cv2.LINE_AA)
        return image

    def begin(self,name):
        self.stage('switch_to_'+name)
        self.pause_other_player(name)
        self.stage('play_'+name)
        image,player=self.find(name)
        for _ in range(2):image,player=self.read_player(player)
        self.click_player(image,player,before_press=lambda:self.read_player(player))
        time.sleep(2.)  # Actual unrecorded preview before a requested replay.
        self.stage('pause_for_replay_'+name)
        image,player=self.read_player(player)
        self.click_player(image,player,before_press=lambda:self.read_player(player))
        self.stage('reset_replay_'+name)
        image,player=self.read_player(player)
        image,player=self.reset_for_recording(image,player)
        self.stage('replay_'+name)
        image,player=self.find(name)
        self.start_recording_player(image,player,self.states[name]['total'])
        return player
