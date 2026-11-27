"""Actual OCR on offline old-page renderings; no native input or online tasks."""
import sys,json,time,threading
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    import cv2
    from vision import Detector
    from scripts.offline_player_panel import PlayerPanel
    from player_pixel_cache import lookup as real_lookup
    import player_clock_templates as clocks
    from playback import parse_timer
    import numpy as np
    real_teach=clocks.teach
    debug=[]
    def explain(flow,image,player,lines):
        from conversation_ocr import split_joined_lines
        candidates=[(q,text) for q,text,score in split_joined_lines(lines,image) if score>=.8 and parse_timer(text)==player['timer']]
        details=[]
        for q,text in candidates:
            q=np.asarray(q);x,y=np.floor(q.min(axis=0)).astype(int);r,b=np.ceil(q.max(axis=0)).astype(int)
            box=(max(0,x-3),max(0,y-3),min(image.shape[1],max(r+12,x+180)),min(image.shape[0],b+4))
            details.append({'text':text,'characters':len(''.join(text.split())),'glyphs':len(clocks.glyphs(image,box)), 'box':list(map(int,box))})
        real_teach(flow,image,player,lines)
        debug.append({'timer':player['timer'],'candidates':details,'atlas':list(getattr(flow,'player_clock_templates',{}).get('A',{}).get('atlas',{}))})
    clocks.teach=explain
    out=ROOT/'artifacts/player_state_templates';out.mkdir(exist_ok=True)
    detector=Detector();rpc=[];request=detector.ocr.request
    def counted(method,*a,**kw):
        start=time.monotonic()
        try:return request(method,*a,**kw)
        finally:rpc.append({'method':method,'seconds':time.monotonic()-start})
    detector.ocr.request=counted;rows=[]
    # Exclude worker startup from both paths' measured state transitions.
    detector.ui_lines(cv2.imread(str(ROOT/'tests/fixtures/nov11_conversation_identity.png')),max_aspect=24)
    for case,total in [('short_AB',16),('long_AB',74),('short_plain_play',57)]:
        for mode in ('previous','templates'):
            folder=out/(case+'_'+mode);folder.mkdir(exist_ok=True)
            f=PlayerPanel(ROOT,folder,(('prompt','15098389'),('run','27937')),detector,lambda *a,**k:None,lambda *a:None,'new_prefetch_tracking')
            f.states['A']['total']=total
            if case=='short_plain_play':f.plain_play=True
            anchor={'name':'A','header':(644,396,100,20),'button':(652,473,42,18)}
            current={'value':0,'playing':False}
            def picture():
                f.states['A']['position']=current['value'];f.states['A']['start']=None
                image=f.picture()
                if current['playing'] or case=='short_plain_play':
                    image[468:497,647:723]=(24,24,36)
                    cv2.putText(image,'Pause' if current['playing'] else 'Play',(652,487),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                return image
            f.grab=lambda h:(picture(),None)
            def previous_lookup(flow,image,p,**kw):
                for saved in getattr(flow,'player_pixel_cache',{}).values():saved['history']=[]
                return real_lookup(flow,image,p,**kw)
            sequence=[(0,False),(0,False),(2,True),(2,True),(0,False),(0,True),
                      (3,True),(6,True),(9,True),(12,True),(15,True),(total,False),(total,False),(0,False)]
            # Give both paths identical OCR/crop warm-up, but discard every
            # learned player state before measuring the actual sequence.
            with patch('player_pixel_cache.lookup',return_value=None),patch('player_clock_templates.read',return_value=None):
                for value,playing in sequence:
                    current.update(value=value,playing=playing)
                    f.read_player(anchor)
            f.player_pixel_cache={};f.player_clock_templates={}
            f.verified_visual_profiles=[]
            f.player_pixel_cache_hits=0;f.player_clock_template_hits=0
            begin=time.monotonic();start=len(rpc);steps=[]
            with patch('player_pixel_cache.lookup',side_effect=previous_lookup if mode=='previous' else real_lookup), \
                 patch('player_clock_templates.read',return_value=None) if mode=='previous' else patch('player_clock_templates.read',wraps=__import__('player_clock_templates').read):
                for value,playing in sequence:
                    current.update(value=value,playing=playing);before=len(rpc);t=time.monotonic()
                    image,p=f.read_player(anchor)
                    if p['timer']!=(value,total) or (p['control']=='pause')!=playing:raise AssertionError((case,value,p))
                    steps.append({'time':value,'playing':playing,'ocr_calls':len(rpc)-before,'seconds':time.monotonic()-t})
            row={'case':case,'mode':mode,'ocr_calls':len(rpc)-start,'seconds':time.monotonic()-begin,
                 'glyph_hits':getattr(f,'player_clock_template_hits',0),'pixel_hits':getattr(f,'player_pixel_cache_hits',0),
                 'learned_digits':list(getattr(f,'player_clock_templates',{}).get('A',{}).get('atlas',{})), 'steps':steps}
            rows.append(row);print({k:v for k,v in row.items() if k!='steps'},flush=True)
            (out/'report.json').write_text(json.dumps({'runs':rows,'native_input':False,
                'limits':'Three synthetic timer/control variants on an archived real page. Actual production OCR/read code. Does not measure native playback or model inference.'},indent=2))
            (out/'learning_diagnostics.json').write_text(json.dumps(debug,indent=2))
if __name__=='__main__':main()
