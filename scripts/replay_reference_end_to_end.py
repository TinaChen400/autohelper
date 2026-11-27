"""Production reference orchestration with saved audio and virtual UI only.

Real-time mode consumes WAVs at their recorded rate (silently); no live device,
network task page or native input is used. Header observations come from saved
metadata because no start-page screenshot exists for this archived question.
"""
import argparse,hashlib,json,random,shutil,sys,threading,time,wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser();parser.add_argument('--realtime',action='store_true')
    parser.add_argument('--instrument-players',action='store_true')
    parser.add_argument('--mode',choices=('both','old_serial','new_prefetch_tracking'),default='both')
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    import cv2
    import numpy as np
    from vision import Detector
    from conversation_reference import run_reference
    from conversation_auto import ConversationAuto
    from conversation_form import checked_screen,control_box
    from rating_reader import judgment_name
    from scripts.benchmark_scroll_tracking import scroll
    source=ROOT/'artifacts/conversation_auto/20261104_185516_215636'
    out=ROOT/'artifacts'/('detailed_reference_replay' if args.instrument_players else 'realtime_reference_replay');out.mkdir(exist_ok=True)
    if args.output:out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    base=cv2.imread(str(source/'before_fill.png'));real_detector=Detector()
    setup=time.monotonic();layout=checked_screen(real_detector,base,keys=('speaker',))
    setup_seconds=time.monotonic()-setup
    identity=tuple(tuple(v) for v in json.loads((source/'identity.json').read_text()))
    reference_names=json.loads((source/'task_variant.json').read_text())['reference_required']
    names=(*reference_names,'A','B');hashes={n:hashlib.sha256((source/(n+'.wav')).read_bytes()).hexdigest() for n in names}
    results=[]
    profile={'stage':'setup','ocr':[]};original_request=real_detector.ocr.request
    def request(method,*a,**kw):
        start=time.monotonic()
        try:return original_request(method,*a,**kw)
        finally:profile['ocr'].append({'stage':profile['stage'],'method':method,'seconds':time.monotonic()-start})
    real_detector.ocr.request=request

    modes=('old_serial','new_prefetch_tracking') if args.mode=='both' else (args.mode,)
    for mode in modes:
        folder=out/mode;folder.mkdir(exist_ok=True)
        (folder/'identity.json').write_text(json.dumps(identity),encoding='utf-8')
        started=time.monotonic();events=[];rng=random.Random(12112026);state={'offset':0,'choice':None,'submitted':False}
        profile['stage']='initial_metadata';profile['ocr']=[];profile['since']=started;profile['segments']=[]
        initial=layout['rows'][0]
        if initial['selection_state']=='selected':state['choice']=judgment_name(initial['selected'])
        bodies={judgment_name(n):control_box(base,b) or b for n,b in initial['options'].items()}
        submit_body=control_box(base,layout['submit_boxes'][0]) or layout['submit_boxes'][0]
        def log(kind,**data):
            events.append({'at_seconds':round(time.monotonic()-started,3),'kind':kind,**data})
            (folder/'offline_events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2),encoding='utf-8')
        def lines():
            marker=(('prompt','99999998'),('run','99998')) if state['submitted'] else identity
            text='Prompt #'+dict(marker)['prompt']+' Run #'+dict(marker)['run']
            return [(np.array([[1400,145],[1900,145],[1900,167],[1400,167]]),text,.99)]
        def stage(value):
            now=time.monotonic();profile['segments'].append({'stage':profile['stage'],'seconds':now-profile['since']})
            profile['since']=now;profile['stage']=value;log('profile_stage',stage=value)
        panel=None
        if args.instrument_players:
            from scripts.offline_player_panel import PlayerPanel
            panel=PlayerPanel(ROOT,folder,identity,real_detector,log,stage,mode)
        def picture():
            image=scroll(base,state['offset'])
            if state['choice']:
                x,y,w,h=bodies[state['choice']];y+=state['offset']
                cv2.rectangle(image,(x+1,y+1),(x+w-2,y+h-2),(240,120,50) if state['choice']=='A' else (30,150,250),-1)
                cv2.putText(image,'Conversation '+state['choice'],(x+4,y+h-7),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,255,255),1,cv2.LINE_AA)
            x,y,w,h=submit_body
            cv2.rectangle(image,(x+1,y+1),(x+w-2,y+h-2),(24,24,36) if state['choice'] else (160,160,160),-1)
            cv2.putText(image,'Submit ratings',(x+4,y+h-8),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,255,255),1,cv2.LINE_AA)
            return image
        class Mouse:
            interference_count=0;context_wait_seconds=None
            def check(self):pass
            def move(self,*a,**k):pass
            def wait(self,seconds):time.sleep(seconds)
            def click_box(self,box,shape,before_press=None,**kwargs):
                if before_press:before_press()
                x,y=box[0]+box[2]/2,box[1]+box[3]/2
                bx,by,bw,bh=submit_body
                if bx<=x<=bx+bw and by<=y<=by+bh:
                    if state['submitted']:raise AssertionError('Duplicate virtual submit')
                    expected=json.loads((folder/'reference_result.json').read_text(encoding='utf-8'))['judgment']
                    if state['choice']!=expected:raise AssertionError('Virtual submission differs from fresh model candidate')
                    state['submitted']=True;log('virtual_submit',choice=state['choice']);return
                hits=[name for name,(bx,by,bw,bh) in bodies.items() if bx<=x<=bx+bw and by+state['offset']<=y<=by+state['offset']+bh]
                if len(hits)!=1:raise AssertionError('Click missed moved virtual control')
                state['choice']=hits[0];log('virtual_rating_click',choice=hits[0],offset=state['offset'])
        class DetectorProxy:
            def __getattr__(self,name):return getattr(real_detector,name)
            def read_question_marker(self,*a,**k):
                self.last_marker_lines=lines()
                return (('prompt','99999998'),('run','99998')) if state['submitted'] else identity
        class Flow:
            def __init__(self):
                self.folder=folder;self.identity=identity;self.hwnd=0;self.durations={};self.detector=DetectorProxy()
                self.event=threading.Event();self.mouse=Mouse();self.submit=True;self.allow_candidate_auto_submit=True
                self.capture_resume_source=None;self.identity_patch=None
                self.grab=lambda h:(picture(),None)
            def status(self,text):log('status',text=text)
            def send(self,kind,value):log('message',message_kind=kind)
            def mark_phase(self,phase):stage(phase);log('phase',phase=phase)
            def bind_identity_pixels(self,*a):self.identity_patch=None
            def same_identity_pixels(self,*a):return False
            def top(self):state['offset']=0;return picture(),lines(),{}
            def scroll_page(self,*a,**k):
                state['offset']=0 if not k.get('down',True) else rng.randint(-70,70)
                log('virtual_scroll',offset=state['offset'])
            def observe(self):return picture(),lines(),{}
            def find(self,name):
                proof=json.loads((source/(name+'_playback.json')).read_text())
                return picture(),{'name':name,'timer':(0,proof['expected_seconds']),'control':'play '+name.lower()}
            def ensure_listening_started(self):log('virtual_start_listening')
            def record(self,name):
                anchor=None
                if panel is not None and name in ('A','B'):anchor=panel.begin(name)
                stage('capture_'+name)
                log('saved_audio_start',name=name)
                began=time.monotonic()
                with wave.open(str(source/(name+'.wav')),'rb') as inp:
                    rate=inp.getframerate();frames=0
                    with wave.open(str(folder/(name+'.wav')),'wb') as dest:
                        dest.setparams(inp.getparams())
                        next_poll=3.
                        while True:
                            chunk=inp.readframes(rate//5)
                            if not chunk:break
                            dest.writeframesraw(chunk);frames+=len(chunk)//(inp.getsampwidth()*inp.getnchannels())
                            if args.realtime:time.sleep(max(0,frames/rate-(time.monotonic()-began)))
                            if anchor is not None and frames/rate>=next_poll:
                                panel.read_player(anchor);next_poll+=3.
                if anchor is not None:panel.read_player(anchor)
                assert hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest()==hashes[name]
                proof=json.loads((source/(name+'_playback.json')).read_text())
                shutil.copyfile(source/(name+'_playback.json'),folder/(name+'_playback.json'))
                self.durations[name]=proof['expected_seconds'];log('saved_audio_end',name=name,audio_seconds=frames/rate)
            wait_for_manual_submit=ConversationAuto.wait_for_manual_submit
        flow=Flow()
        schema_lines=lines()+[(np.zeros((4,2)),'single speaker; Speaker 1 reference; two versions',.99)]
        patches=[patch('conversation_reference.read_reference_schema',return_value=(tuple(reference_names),schema_lines)),
            patch('conversation_resume.same_question_recording_sources',return_value=[]),
            patch('human_mouse.HumanMouse',side_effect=AssertionError('Native input forbidden in offline replay'))]
        if mode=='old_serial':
            patches.extend([patch('conversation_form_prefetch.prepare',return_value=None),patch('conversation_form_prefetch.reuse',return_value=None)])
            if args.instrument_players:patches.append(patch('player_pixel_cache.lookup',return_value=None))
        from contextlib import ExitStack
        with ExitStack() as stack:
            for p in patches:stack.enter_context(p)
            try:advanced=run_reference(flow)
            except Exception as exc:
                log('failure',error=str(exc));cv2.imwrite(str(folder/'offline_failure.png'),picture());raise
        elapsed=time.monotonic()-started;stage('done')
        result=json.loads((folder/'reference_result.json').read_text(encoding='utf-8'))
        audio_seconds=sum(e['audio_seconds'] for e in events if e['kind']=='saved_audio_end')
        if args.instrument_players:
            from collections import defaultdict
            groups=defaultdict(lambda:{'ocr_calls':0,'ocr_seconds':0.,'clicks':0,'wall_seconds':0.})
            for item in profile['segments']:groups[item['stage']]['wall_seconds']+=item['seconds']
            for item in profile['ocr']:
                g=groups[item['stage']];g['ocr_calls']+=1;g['ocr_seconds']+=item['seconds']
            last_stage='initial_metadata'
            for e in events:
                if e['kind']=='profile_stage':last_stage=e['stage']
                if e['kind'] in ('player_click','virtual_rating_click','virtual_submit'):groups[last_stage]['clicks']+=1
            (folder/'ocr_profile.json').write_text(json.dumps(profile['ocr'],indent=2),encoding='utf-8')
            (folder/'stage_summary.json').write_text(json.dumps(dict(groups),indent=2),encoding='utf-8')
        results.append({'mode':mode,'wall_seconds':round(elapsed,3),'saved_audio_seconds':audio_seconds,
            'non_audio_seconds':round(elapsed-audio_seconds if args.realtime else elapsed,3),
            'fresh_model_answer':result['judgment'],'virtual_submit_confirmed':advanced is True,
            'rating_clicks':sum(e['kind']=='virtual_rating_click' for e in events),
            'submit_clicks':sum(e['kind']=='virtual_submit' for e in events)})
        if args.instrument_players:results[-1]['stages']=dict(groups)
        report={'source':source.name,'realtime_saved_audio':args.realtime,'runs':results,
            'offline_fixture_setup_seconds':round(setup_seconds,3),'real_ui_operated':False,
            'original_audio_hashes_unchanged':all(hashlib.sha256((source/(n+'.wav')).read_bytes()).hexdigest()==h for n,h in hashes.items()),
            'limitations':['Native KVM input, real task-page loading and audio hardware are virtualized.',
                'Initial task-header OCR is substituted with immutable archived identity/schema metadata.',
                'WAV playback/capture is silent real-rate file injection, not speaker/microphone recording.',
                'Fresh model inference and production form OCR, fill, submit and next-ID confirmation code actually execute.']}
        if args.instrument_players:
            report['limitations'].append('A/B controller/timer pixels are rendered on an archived player page and tied to a virtual clock. Reference audio native controls and initial header remain metadata-driven.')
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(results[-1],flush=True)


if __name__=='__main__':main()
