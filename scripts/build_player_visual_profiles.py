"""Build exact profiles with actual OCR on explicitly rendered offline pixels.

The synthetic profile is labelled as such. It is not evidence of native-web
font coverage; new live fonts must match pixels or use bounded supplements.
"""
import json,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    import cv2
    from vision import Detector
    from scripts.offline_player_panel import PlayerPanel
    from player_visual_profiles import button_mask,same,PATH
    from player_clock_templates import teach
    detector=Detector();out=ROOT/'artifacts/visual_profile_build';out.mkdir(exist_ok=True)
    flow=PlayerPanel(ROOT,out,(('prompt','15098389'),('run','27937')),detector,lambda *a,**k:None,lambda *a:None,'new_prefetch_tracking')
    flow.visual_profile_library=[]  # No circular validation against the output.
    flow.states['A']['total']=74;current={'second':0,'playing':False}
    def picture():
        flow.states['A']['position']=current['second'];flow.states['A']['start']=None
        im=flow.picture()
        if current['playing'] or current.get('label'):
            im[468:497,647:723]=(24,24,36)
            cv2.putText(im,current.get('label') or 'Pause',(652,487),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
        return im
    flow.grab=lambda h:(picture(),None)
    anchor={'name':'A','header':(644,396,100,20),'button':(652,473,42,18)}
    controls=[];evidence=[]
    with patch('player_pixel_cache.lookup',return_value=None),patch('player_clock_templates.read',return_value=None):
        for second,playing in [(i,True) for i in range(20)]+[(0,False),(74,False)]:
            current.update(second=second,playing=playing)
            image,p=flow.read_player(anchor)
            assert p['timer']==(second,74) and (p['control']=='pause')==playing,p
            mask=button_mask(image,p)
            if mask is not None:
                label='pause' if playing else 'play'
                if not any(label==c and same(mask[0],t) for t,c in controls):controls.append((mask[0],label))
            evidence.append({'second':second,'playing':playing,'ocr_result':p})
        for label in ('Play','Resume'):
            current.update(second=0,playing=False,label=label)
            image,p=flow.read_player(anchor)
            assert p['control']==('resume' if label=='Resume' else 'play a')
            mask=button_mask(image,p)
            if mask is not None:controls.append((mask[0],'resume' if label=='Resume' else 'play'))
        current.pop('label',None)
        b={'name':'B','header':(644,789,100,20),'button':(652,864,42,18)}
        image,p=flow.read_player(b)
        assert p['control']=='play b'
        mask=button_mask(image,p)
        if mask is not None:controls.append((mask[0],'play'))
    atlas=flow.player_clock_templates['A']['atlas']
    assert set('0123456789:/')<=atlas.keys(),atlas.keys()
    assert {'play','pause'}<={c for _,c in controls}
    profile={'source':'archived nov11 page with explicitly synthetic OpenCV .45 timer/control pixels',
             'atlas':{c:[t.astype(int).tolist() for t in ts] for c,ts in atlas.items()},
             'controls':[(t.astype(int).tolist(),c) for t,c in controls]}
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_text(json.dumps({'version':1,'profiles':[profile]},indent=2),encoding='utf-8')
    (out/'evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print('Verified digits:',sorted(atlas),'controls:',[c for _,c in controls],flush=True)
if __name__=='__main__':main()
