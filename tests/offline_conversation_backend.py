"""Saved-media workflow adapter. All input, focus and page changes are virtual."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np

from conversation_auto import ConversationAuto as ProductionFlow,QuestionChanged,start_conversation
from conversation_form import KEYS
from rating_reader import button_region,refresh_selections,submit_enabled,judgment_name

ROOT=Path(__file__).resolve().parents[1]
SOURCES=('20261104_082304_954561','20261104_083921_347396','20261104_084844_443671')


class OfflineBackend:
    def __init__(self,folder,scenario,questions=9):
        self.folder=Path(folder);self.folder.mkdir(parents=True)
        self.scenario=scenario;self.questions=questions;self.index=0;self.clock=0.
        self.stopped=False;self.pending=None;self.transition_step=0;self.new_reads=0
        self.actions=[];self.messages=[];self.attempts={};self.accepted=[];self.unknown_waits=0
        self.start_calls=0;self.rebind_seen=set();self.dropped=set();self.wait_calls=0
        self.event=SimpleNamespace(is_set=lambda:self.stopped,wait=self.wait)
        fixtures=ROOT/'tests/fixtures'
        old=cv2.imread(str(fixtures/'nov4_conversation_before.png'))
        self.base=np.full((old.shape[0]+60,old.shape[1],3),255,np.uint8);self.base[60:]=old
        self.layout=json.loads((fixtures/'nov4_conversation_form.json').read_text())
        for row in self.layout['rows']:
            row['label_box'][1]+=60
            for box in row['options'].values():box[1]+=60
        self.layout['submit_boxes'][0][1]+=60
        self.layout['guard_boxes']=[(8,2,440,40)]
        self.bodies={}
        for row in self.layout['rows']:
            for option,box in row['options'].items():
                pad=max(5,round(box[3]*.4))
                fallback=(box[0]-pad,box[1]-pad,box[2]+2*pad,box[3]+2*pad)
                self.bodies[(row['key'],option)]=button_region(self.base,box,padding=max(40,box[3]*3)) or fallback
        box=self.layout['submit_boxes'][0]
        self.submit_body=button_region(self.base,box,padding=70) or box
        self.choices={};self.visible=self.marker(0)
        self.detector=SimpleNamespace(ocr=self.ocr,ui_lines=lambda image,**kw:self.lines(),
                                      rating_lines=lambda image:self.lines())

    def source(self,index=None):
        index=self.index if index is None else index
        return ROOT/'artifacts/conversation_auto'/SOURCES[index%len(SOURCES)]

    def marker(self,index):
        if index>=self.questions:return (('prompt','99999999'),('run','99999'))
        return tuple(tuple(v) for v in json.loads((self.source(index)/'identity.json').read_text()))

    def lines(self):
        if not self.visible:return []
        text='Prompt #'+dict(self.visible)['prompt']+' Run #'+dict(self.visible)['run']
        return [(np.array([[10,4],[445,4],[445,34],[10,34]]),text,1.)]

    def picture(self):
        image=self.base.copy()
        if self.visible:
            cv2.putText(image,self.lines()[0][1],(10,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(30,30,30),1,cv2.LINE_AA)
        for row in self.layout['rows']:
            choice=self.choices.get(row['key'])
            if choice is None:continue
            option=next(n for n in row['options'] if judgment_name(n)==choice)
            x,y,w,h=self.bodies[(row['key'],option)]
            color=(220,220,220) if choice.startswith('Both') else (240,120,50) if choice=='A' else (30,150,250) if choice=='B' else (40,30,25)
            cv2.rectangle(image,(x+1,y+1),(x+w-2,y+h-2),color,-1)
            cv2.putText(image,option,(x+4,y+h-8),cv2.FONT_HERSHEY_SIMPLEX,.38,
                        (35,35,35) if choice.startswith('Both') else (255,255,255),1,cv2.LINE_AA)
        x,y,w,h=self.submit_body
        cv2.rectangle(image,(x+1,y+1),(x+w-2,y+h-2),(40,30,25) if len(self.choices)==5 else (170,170,170),-1)
        cv2.putText(image,'Submit ratings',(x+6,y+h-10),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA)
        return image

    def screen(self,detector,image):
        return {**deepcopy(self.layout),'rows':refresh_selections(image,self.layout['rows']),
                'submit_enabled':submit_enabled(image,self.layout['submit_boxes'])}

    def wait(self,seconds):
        self.clock+=seconds
        self.wait_calls+=1
        if self.wait_calls>self.questions*40+100:raise AssertionError('offline wait budget exceeded')
        if self.pending is not None:
            old,new=self.pending
            if self.scenario in ('delayed','combined'):
                sequence=[old]*5+[(),(('prompt','88888888'),('run','88888')),new,new]
            else:sequence=[old,(),new,new]
            self.visible=sequence[min(self.transition_step,len(sequence)-1)]
            self.transition_step+=1
            if self.visible==new and not self.transition_advanced:
                self.transition_advanced=True
                if self.pending_from_index+1<self.questions:
                    self.index=self.pending_from_index+1;self.choices={}
        elif self.scenario=='unknown_submit' and self.actions and self.actions[-1]['kind']=='submit':
            self.unknown_waits+=1
            if self.unknown_waits>=10:self.stopped=True
        return self.stopped

    def ocr(self,image,**kwargs):
        if self.pending is not None:
            old,new=self.pending
            if self.visible==new:
                self.new_reads+=1
                if self.new_reads>=2:
                    self.pending=None
                    if self.pending_from_index+1>=self.questions:self.stopped=True
            else:self.new_reads=0
        return self.lines(),0.

    def submit(self):
        if self.pending is not None:raise AssertionError('duplicate Submit during unknown outcome')
        if len(self.choices)!=5:raise AssertionError('partial form submitted')
        review=json.loads((self.source()/'conversation_review.json').read_text(encoding='utf-8'))
        expected={key:review['judgments'][key]['judgment'] for key in KEYS}
        if self.choices!=expected:raise AssertionError('submitted choices differ from saved candidate')
        self.actions.append({'kind':'submit','index':self.index,'question':self.marker(self.index),'at':self.clock})
        if self.scenario=='unknown_submit':return
        self.accepted.append(self.index)
        self.pending=(self.marker(self.index),self.marker(self.index+1))
        self.pending_from_index=self.index;self.transition_advanced=False
        self.transition_step=0;self.new_reads=0

    class Mouse:
        def __init__(self,backend):self.backend=backend;self.interference_count=0
        def check(self):
            if self.backend.stopped:raise RuntimeError('offline event stopped')
        def wait(self,seconds):self.backend.clock+=seconds
        def move(self,*args,**kwargs):self.check()
        def scroll(self,*args,**kwargs):self.check()
        def click_box(self,box,shape,before_press=None,quick=False):
            self.check()
            if before_press:before_press()
            b=self.backend;x,y=box[0]+box[2]/2,box[1]+box[3]/2
            bx,by,bw,bh=b.submit_body
            if bx<=x<=bx+bw and by<=y<=by+bh:
                b.submit();return
            hits=[(key,option) for (key,option),(bx,by,bw,bh) in b.bodies.items()
                  if bx<=x<=bx+bw and by<=y<=by+bh]
            if len(hits)!=1:raise AssertionError('virtual click did not hit a unique bound control')
            key,option=hits[0];token=(b.index,key)
            drop=b.scenario in ('lost_click','combined') and key=='naturalness' and token not in b.dropped
            b.actions.append({'kind':'rating','index':b.index,'key':key,'choice':judgment_name(option),'dropped':drop,'at':b.clock})
            if drop:b.dropped.add(token)
            else:b.choices[key]=judgment_name(option)


def run_case(folder,scenario,questions=9):
    backend=OfflineBackend(folder,scenario,questions)
    class OfflineFlow(ProductionFlow):
        def __init__(self,hwnd,detector,event,send,**kwargs):
            self.backend=backend;self.hwnd=hwnd;self.detector=detector;self.event=event;self.send=send
            self.mouse=backend.Mouse(backend);self.identity=();self.capture=None;self.current_capture_folder=None
            self.last_player=None;self.next_model_motion=0;self.durations={};self.replay_driver=None
            self.replay_revision=None;self.source_replays_added=False;self.replay_interrupted=False;self.replay_error=None
            self.web_replays=False;self.background_listening=False;self.submit=kwargs['submit']
            self.allow_candidate_auto_submit=kwargs['allow_candidate_auto_submit'];self.offline_replay=True
            self.grab=lambda hwnd:(backend.picture(),None)
            attempt=backend.attempts.get(backend.index,0)+1;backend.attempts[backend.index]=attempt
            self.folder=backend.folder/('question_%02d_attempt_%02d'%(backend.index,attempt));self.folder.mkdir()
        @property
        def resume_source(self):return backend.source()
        @resume_source.setter
        def resume_source(self,value):pass
        def top(self):
            if backend.scenario=='manual_selection' and not backend.choices:
                review=json.loads((backend.source()/'conversation_review.json').read_text(encoding='utf-8'))
                key='responsiveness'
                backend.choices[key]=review['judgments'][key]['judgment']
                self.mouse.interference_count+=1
                backend.actions.append({'kind':'manual_rating','index':backend.index,'key':key})
            if backend.scenario in ('ocr_rebind','combined') and backend.index%3==1 and backend.index not in backend.rebind_seen:
                backend.rebind_seen.add(backend.index)
                raise QuestionChanged('injected transient identity read')
            return super().top()
        def find(self,name):
            image,_,_=self.observe()
            proof=json.loads((backend.source()/(name+'_playback.json')).read_text())
            total=proof['expected_seconds']
            return image,{'name':name,'timer':(total,total),'control':'play '+name.lower(),
                'heard_full':True,'header':(10,4,100,20),'button':(10,30,60,20)}
    def start(action):
        backend.start_calls+=1
        action(backend.event,lambda kind,payload:backend.messages.append((kind,payload)))
    app=SimpleNamespace(select_window=lambda:1,activate=lambda hwnd:None,detector=backend.detector,
        conversation_auto_submit=True,start_task=start)
    with patch('conversation_auto.ConversationAuto',OfflineFlow), \
            patch('conversation_form.checked_screen',side_effect=backend.screen), \
            patch('conversation_form.observed_screen',side_effect=lambda image,lines:backend.screen(None,image)), \
            patch('audio_lab.local_service.ensure_service'), \
            patch('audio_lab.runtime_health.require_cuda'), \
            patch('human_mouse.HumanMouse',side_effect=AssertionError('native input is forbidden in offline replay')):
        try:start_conversation(app)
        except Exception:
            image=backend.picture();cv2.imwrite(str(backend.folder/'failure.png'),image)
            (backend.folder/'failure_state.json').write_text(json.dumps({'choices':backend.choices,
                'rows':backend.screen(None,image)['rows'],'actions':backend.actions},ensure_ascii=False,indent=2),encoding='utf-8')
            raise
    attempts=list(backend.folder.glob('question_*/submit_attempt.json'))
    confirmed=[json.loads(path.read_text()) for path in attempts]
    result={'scenario':scenario,'questions_requested':questions,'start_task_calls':backend.start_calls,
        'scopes_created':sum(backend.attempts.values()),'submitted':len(attempts),'accepted':len(backend.accepted),
        'confirmed_next_question':sum(r['outcome']=='confirmed_new_question' for r in confirmed),
        'rating_clicks':sum(a['kind']=='rating' for a in backend.actions),'lost_clicks_injected':len(backend.dropped),
        'identity_rebinds_injected':len(backend.rebind_seen),'native_ui_operated':False,
        'scope':'production flow and input loop; saved media/results and screenshot-derived virtual controls',
        'actions':backend.actions}
    if scenario=='unknown_submit':
        result['passed']=len(attempts)==1 and len(backend.accepted)==0 and backend.start_calls==1
        result['outcome']='unknown_submit_waited_without_retry'
    else:
        result['passed']=(len(attempts)==questions and len(set(backend.accepted))==questions
                          and result['confirmed_next_question']==questions and backend.start_calls==1)
    if scenario=='manual_selection':
        result['passed'] &= not any(a['kind']=='rating' and a['key']=='responsiveness' for a in backend.actions)
    (backend.folder/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
