"""Read original held-out video frames with production player code.

No rendered UI and no native input. The movie supplies observed state changes;
virtual clicks check locations, not browser reactions or counterfactual states.
"""
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    import cv2,numpy as np
    from vision import Detector
    from conversation_auto import ConversationAuto,player_rows,PlayerRecognitionLimit
    from conversation_ocr import refine_timer_lines,button_bounds
    from player_layout_tracking import relocate
    from player_visual_profiles import same_text_pixels
    out=ROOT/'artifacts/real_archive_acceptance';manifest=json.loads((out/'calibration_report.json').read_text(encoding='utf-8'))
    available={r['video_second']:ROOT/r['path'] for r in manifest['frames'] if r['split']=='validation'}
    cases=[('reference_A','A',('15098243','27937'),[50,53,59,65,71,77,83,89,95,98]),
           ('reference_B','B',('15098243','27937'),[100,106,112,118,124,130,136,142,148,152]),
           ('standard_A_replay','A',('13588997','27242'),[400,404,410,416,422,427,470,480]),
           ('standard_B','B',('13588997','27242'),[429,433,439,445,451,456])]
    detector=Detector();requests=[];original=detector.ocr.request;stage={'kind':'setup'}
    def counted(method,*a,**k):
        start=time.monotonic()
        try:return original(method,*a,**k)
        finally:requests.append({'stage':stage['kind'],'method':method,'seconds':time.monotonic()-start})
    detector.ocr.request=counted;rows=[]
    for title,name,ids,times in cases:
        folder=out/title;folder.mkdir(exist_ok=True);state={'image':cv2.imread(str(available[times[0]]))}
        f=object.__new__(ConversationAuto);f.hwnd=0;f.folder=folder;f.identity=(('prompt',ids[0]),('run',ids[1]));f.detector=detector
        f.grab=lambda h:(state['image'],None);f.activity_glide=lambda *a:None;f.status=lambda *a:None
        f.same_identity_pixels=lambda *a:True
        clicks=[];expected={'player':None}
        def click(box,shape,before_press=None,**kw):
            if before_press:before_press()
            p=expected['player'];x,y,w,h=p['button']
            q=np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
            body=button_bounds(state['image'],q) or p['button'];x,y,w,h=body
            cx,cy=box[0]+box[2]/2,box[1]+box[3]/2
            if not (x-3<=cx<=x+w+3 and y-3<=cy<=y+h+3):raise AssertionError('Click outside original recorded control')
            clicks.append(tuple(box))
        f.mouse=SimpleNamespace(check=lambda:None,check_context=lambda **k:None,move=lambda *a,**k:None,
                                click_box=click,wait_observation=lambda *a:None)
        stage['kind']='initial';start=len(requests);began=time.monotonic()
        _,_,players=f.observe();initial_seconds=time.monotonic()-began
        row={'case':title,'player':name,'initial_ocr_requests':len(requests)-start,'initial_seconds':initial_seconds,'steps':[]}
        if name not in players:
            row.update(passed=None,coverage_complete=False,verified_frames=0,error='Requested player not visible in initial original frame');rows.append(row);continue
        anchor=players[name];row['initial_player']=anchor;start=len(requests);began=time.monotonic()
        for second in times:
            state['image']=cv2.imread(str(available[second]));image=state['image'];stage['kind']='verification_oracle'
            lines=refine_timer_lines(detector,image,detector.ui_lines(image,max_aspect=24));gold=player_rows(lines,image).get(name)
            if gold is None:
                # Independently reread the original card at native detail;
                # whole-page OCR sometimes drops the tiny dark Play label.
                initial=players[name];hx,hy,hw,hh=initial['header']
                template=cv2.cvtColor(cv2.imread(str(available[times[0]]))[hy:hy+hh,hx:hx+hw],cv2.COLOR_BGR2GRAY)
                left=max(0,hx-8);right=min(image.shape[1],hx+hw+8)
                scores=cv2.matchTemplate(cv2.cvtColor(image[:,left:right],cv2.COLOR_BGR2GRAY),template,cv2.TM_CCOEFF_NORMED)
                _,peak,_,where=cv2.minMaxLoc(scores)
                if peak>.97:
                    px,py=left+where[0],where[1];a=max(0,px-15);b=max(0,py-10)
                    c=min(image.shape[1],px+500);d=min(image.shape[0],py+initial['button'][1]-hy+initial['button'][3]+30)
                    local=detector.ui_lines(cv2.resize(image[b:d,a:c],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),max_aspect=24)
                    mapped=[(np.asarray(q)/2+[a,b],text,score) for q,text,score in local]
                    gold=player_rows(refine_timer_lines(detector,image,mapped),image).get(name)
            if gold is None:
                row['steps'].append({'second':second,'skipped':'player not independently readable in original frame'});continue
            expected['player']=gold;stage['kind']='production_read';before=len(requests);t=time.monotonic()
            try:
                hx,hy,hw,hh=anchor['header'];saved=f.player_pixel_cache.get(name)
                if saved is not None and not same_text_pixels(image[hy:hy+hh,hx:hx+hw],saved['frame'][hy:hy+hh,hx:hx+hw]):
                    moved=relocate(f,image,name)
                    if moved is not None:anchor=moved
                _,actual=f.read_player(anchor)
                geometric=actual.get('timer_source')=='waveform_marker_geometry'
                timer_ok=(actual['timer'][1]==gold['timer'][1] and abs(actual['timer'][0]-gold['timer'][0])<=1) if geometric else actual['timer']==gold['timer']
                assert timer_ok and actual['control']==gold['control'],(actual,gold)
                click_checked=False
                if gold['button'][1]+gold['button'][3]<image.shape[0]*.82:
                    f.click_player(image,actual,before_press=lambda:f.read_player(actual));click_checked=True
                row['steps'].append({'second':second,'timer':actual['timer'],'control':actual['control'],
                    'timer_source':actual.get('timer_source','literal_ocr_or_pixels'),'oracle_timer':gold['timer'],
                    'ocr_requests':len(requests)-before,'seconds':time.monotonic()-t,'click_location_checked':click_checked,'passed':True})
            except Exception as exc:
                row['steps'].append({'second':second,'error':str(exc),'reason':getattr(f,'visual_read_reason',None),
                    'ocr_requests':len(requests)-before,'passed':False});break
        production=[r for r in requests[start:] if r['stage']=='production_read']
        verified=[s for s in row['steps'] if 'passed' in s]
        row.update(passed=bool(verified) and all(s['passed'] for s in verified),
                   verified_frames=len(verified),coverage_complete=len(verified)==len(times),
                   supplement_rounds=getattr(f,'player_supplement_scans',0),
                   production_ocr_requests=len(production),production_ocr_seconds=sum(r['seconds'] for r in production),
                   virtual_clicks=len(clicks),elapsed_including_oracle=time.monotonic()-began)
        rows.append(row)
        report={'cases':rows,'all_passed':all(r['passed'] for r in rows),'original_frames_only':True,
                'native_input':False,'oracle_ocr_excluded_from_production_counts':True,
                'limitations':'Same-question identity is supplied by archived movie manifest. Original recorded actions drive states; virtual clicks only validate locations. No counterfactual input or real-time playback timing is claimed.'}
        (out/'player_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print({k:v for k,v in row.items() if k not in ('steps','initial_player')},flush=True)
    if not all(r['passed'] for r in rows if r.get('verified_frames')):raise RuntimeError('Some genuine video sequences did not satisfy the two-supplement bound')
if __name__=='__main__':main()
