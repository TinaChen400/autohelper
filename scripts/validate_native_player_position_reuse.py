"""Frozen native old pages plus virtual scroll/click; actual OCR and find/read."""
import sys,json,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    import cv2,numpy as np
    from vision import Detector
    from conversation_auto import ConversationAuto
    out=ROOT/'artifacts/native_player_position_reuse';out.mkdir(exist_ok=True)
    detector=Detector();calls=[];actual=detector.ocr.request
    def counted(method,*a,**k):
        start=time.monotonic()
        try:return actual(method,*a,**k)
        finally:calls.append(time.monotonic()-start)
    detector.ocr.request=counted;rows=[]
    for filename in ('nov11_conversation_identity.png','nov11_conversation_players.png'):
        base=cv2.imread(str(ROOT/'tests/fixtures'/filename));state={'image':base};clicks=[]
        f=object.__new__(ConversationAuto);f.hwnd=0;f.identity=();f.detector=detector
        f.folder=out/Path(filename).stem;f.folder.mkdir(exist_ok=True)
        f.grab=lambda h:(state['image'],None);f.activity_glide=lambda *a:None
        f.status=lambda *a:None;f.same_identity_pixels=lambda *a:True
        f.scroll_page=lambda *a,**k:(_ for _ in ()).throw(AssertionError('Unexpected navigation'))
        def click(box,shape,before_press=None,**kw):
            if before_press:before_press()
            clicks.append(list(box))
        f.mouse=SimpleNamespace(check=lambda:None,check_context=lambda **k:None,move=lambda *a,**k:None,
                                click_box=click,wait_observation=lambda *a:None)
        start=len(calls);begin=time.monotonic();_,_,players=f.observe()
        assert {'A','B'}<=players.keys()
        initial_calls=len(calls)-start;initial_seconds=time.monotonic()-begin
        start=len(calls);begin=time.monotonic();steps=[]
        for offset in (0,-40,60,-75,20,0):
            state['image']=cv2.warpAffine(base,np.float32([[1,0,0],[0,1,offset]]),
                (base.shape[1],base.shape[0]),borderValue=(255,255,255))
            for name in ('A','B'):
                before=len(calls);image,p=f.find(name)
                assert abs(p['header'][1]-players[name]['header'][1]-offset)<=1
                f.click_player(image,p,before_press=lambda:f.read_player(p))
                steps.append({'player':name,'offset':offset,'ocr_calls':len(calls)-before})
        row={'fixture':filename,'initial_ocr_calls':initial_calls,'initial_seconds':initial_seconds,
             'reuse_ocr_calls':len(calls)-start,'reuse_seconds':time.monotonic()-begin,
             'virtual_clicks':len(clicks),'tracked':getattr(f,'player_layout_track_hits',0),'steps':steps}
        assert row['reuse_ocr_calls']==0,row
        rows.append(row);print({k:v for k,v in row.items() if k!='steps'},flush=True)
        (out/'report.json').write_text(json.dumps({'runs':rows,'native_input':False,
            'limits':'Native screenshot pixels retained, frozen playback state. Scroll and clicks are virtual; identity held immutable by adapter. Does not establish native dynamic timer accuracy.'},indent=2))
if __name__=='__main__':main()
