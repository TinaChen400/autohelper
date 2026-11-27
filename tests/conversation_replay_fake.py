"""Virtual player backend; never imports or calls native desktop input."""
import math
import random
import threading
import cv2
import numpy as np
from human_mouse import safe_click_point,smooth_path


class VirtualPlayers:
    def __init__(self,durations=None):
        self.durations=durations or {'A':27,'B':27}
        self.now=0.;self.event=threading.Event();self.visible='A'
        self.players={n:{'position':float(t),'playing':False} for n,t in self.durations.items()}
        self.mouse=self.Mouse(self);self.clicks=[];self.motions=[];self.messages=[];self.progress=[]
        self.seek_works=True;self.seek_autoplays=False;self.identity_valid=True;self.manual=False

    def advance(self,seconds):
        self.now+=seconds
        for name,p in self.players.items():
            if p['playing']:
                p['position']=min(self.durations[name],p['position']+seconds)
                if p['position']>=self.durations[name]:
                    p['playing']=False
                    if name=='A':self.players['B'].update(position=0.,playing=True)

    def picture(self,name):
        image=np.full((400,1400,3),255,np.uint8)
        cv2.rectangle(image,(50,100),(550,120),(210,180,100),-1)
        cv2.rectangle(image,(565,100),(1050,120),(190,150,160),-1)
        cv2.putText(image,'Conversation '+name,(50,65),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),1)
        p=self.players[name];elapsed=min(int(p['position']),self.durations[name])
        player={'name':name,'header':(50,45,200,25),'button':(50,145,70,25),
                'control':'pause' if p['playing'] else 'resume',
                'timer':(elapsed,self.durations[name])}
        return image,player

    def find(self,name):self.visible=name;return self.picture(name)
    def read_player(self,anchor):self.visible=anchor['name'];return self.picture(anchor['name'])
    def verify_replay_identity(self):
        if not self.identity_valid:raise RuntimeError('题号变化')
    def guard_replay_action(self):
        if self.manual:raise RuntimeError('人工接管')
    def status(self,text):self.messages.append(text)
    def save_replay_progress(self,progress):self.progress.append(progress)

    class Mouse:
        def __init__(self,flow):self.flow=flow;self.rng=random.Random(42);self.position=(10,10)
        def wait(self,seconds):self.flow.advance(seconds)
        def move(self,point,shape,quick=False):
            self.flow.motions.append({'kind':'virtual_pointer_park','from':self.position,'to':point})
            self.position=point
            self.flow.advance(.1 if quick else .3)
        def click_box(self,box,shape,before_press=None,quick=False):
            flow=self.flow;point=safe_click_point(box,self.rng)
            seconds=.4+min(.35,math.dist(self.position,point)/2400)
            path=smooth_path(self.position,point,max(12,round(seconds*60)),8,
                             easing=self.rng.choice(('smooth','gentle','cosine')))
            flow.motions.append({'kind':'virtual_mouse','path':path,'duration':seconds})
            self.position=point
            flow.advance(seconds)
            if before_press:before_press()
            name=flow.visible;p=flow.players[name];x,y=point
            if 98<=y<=122 and 48<=x<=1052:
                flow.clicks.append({'player':name,'action':'seek','point':point})
                if flow.seek_works:
                    p['position']=max(0.,min(flow.durations[name],(x-50)/1000*flow.durations[name]))
                    p['playing']=flow.seek_autoplays
            elif 140<=y<=175 and 45<=x<=125:
                p['playing']=not p['playing']
                flow.clicks.append({'player':name,'action':'play' if p['playing'] else 'pause','point':point})
            else:raise RuntimeError('虚拟点击未落在播放器控件。')
