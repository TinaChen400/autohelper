"""Count OCR RPCs separately from cached decode calls and virtual clicks."""
import json,sys,tempfile,time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    import cv2
    from vision import Detector
    from conversation_auto import ConversationAuto
    out=ROOT/'artifacts/player_click_benchmark';out.mkdir(exist_ok=True)
    detector=Detector();requests=[];actual=detector.ocr.request
    def counted(method,*args,**kwargs):
        began=time.monotonic()
        try:return actual(method,*args,**kwargs)
        finally:requests.append({'method':method,'seconds':time.monotonic()-began})
    detector.ocr.request=counted
    # Warm worker startup once; do not give either comparison credit for it.
    fixture=cv2.imread(str(ROOT/'tests/fixtures/nov11_conversation_players.png'))
    began=time.monotonic();detector.ui_lines(fixture,max_aspect=24);warm=time.monotonic()-began
    results=[]
    for mode in ('old_decode','new_pixels','new_pixels','old_decode'):
        for filename in ('nov11_conversation_players.png','nov11_conversation_identity.png'):
            image=cv2.imread(str(ROOT/'tests/fixtures'/filename));detector.ui_line_cache={}
            folder=out/(str(len(results))+'_'+mode);folder.mkdir(exist_ok=True)
            f=object.__new__(ConversationAuto);f.folder=folder;f.identity=();f.detector=detector;f.hwnd=0
            clicks=[];f.mouse=SimpleNamespace(check=lambda:None,check_context=lambda **kw:None,
                wait_observation=lambda s:None,move=lambda *a,**k:None)
            def click(box,shape,before_press=None,**kwargs):
                if before_press:before_press()
                clicks.append(tuple(box))
            f.mouse.click_box=click;f.activity_glide=lambda *a:None;f.status=lambda s:None
            f.grab=lambda h:(image.copy(),None);steps=[];start=len(requests)
            began=time.monotonic()
            with (patch('player_pixel_cache.lookup',return_value=None) if mode=='old_decode' else patch('player_pixel_cache.lookup',wraps=__import__('player_pixel_cache').lookup)):
                for n in range(2):
                    before=len(requests);t=time.monotonic();frame,player=f.find('A')
                    steps.append({'kind':'find','seconds':time.monotonic()-t,'ocr_requests':len(requests)-before})
                for n in range(2):
                    before=len(requests);t=time.monotonic();frame,player=f.read_player(player)
                    steps.append({'kind':'preclick_read','seconds':time.monotonic()-t,'ocr_requests':len(requests)-before})
                before=len(requests);t=time.monotonic()
                f.click_player(frame,player,before_press=lambda:f.read_player(player))
                steps.append({'kind':'virtual_click_with_final_check','seconds':time.monotonic()-t,'ocr_requests':len(requests)-before})
            result={'mode':mode,'fixture':filename,'seconds':round(time.monotonic()-began,4),
                'ocr_requests':len(requests)-start,'ocr_seconds':round(sum(x['seconds'] for x in requests[start:]),4),
                'explicit_find_calls':2,'explicit_player_reads':3,'virtual_clicks':len(clicks),
                'find_pixel_hits':getattr(f,'player_find_cache_hits',0),'read_pixel_hits':getattr(f,'player_pixel_cache_hits',0),'steps':steps}
            results.append(result);print({k:v for k,v in result.items() if k!='steps'},flush=True)
            (out/'report.json').write_text(json.dumps({'warmup_seconds':warm,'runs':results,
                'online_operated':False,'scope':'Frozen verified player rows; actual production find/read/click functions, actual OCR, virtual click. Identical frames intentionally model redundant checks, not all future playback states.',
                'limits':'Timer/state/geometry pixel changes require fresh OCR. Counts are worker requests, not neural text-recognition batches; existing OCR has its own caches.'},indent=2),encoding='utf-8')


if __name__=='__main__':main()
