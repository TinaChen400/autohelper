"""Fast deterministic reproduction of bound A/B transitions, actual OCR."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    import numpy as np
    from vision import Detector
    from scripts.offline_player_panel import PlayerPanel
    from player_clock_templates import glyphs
    out=ROOT/'artifacts/bound_player_state_diagnostic';out.mkdir(exist_ok=True)
    f=PlayerPanel(ROOT,out,(('prompt','15098389'),('run','27937')),Detector(),lambda *a,**k:None,lambda *a:None,'new_prefetch_tracking')
    f.position=lambda n:f.states[n]['position']
    _,_,players=f.observe();results=[]
    for name,total in [('A',16),('B',17)]:
        anchor=players[name]
        for value,playing in [(0,False),(0,True),(2,True),(2,False),(0,False),(0,True),(3,True),(6,True),(9,True),(12,True),(15,True),(total,False)]:
            f.states[name].update(position=value,start=1 if playing else None)
            try:
                _,p=f.read_player(anchor)
                assert p['timer']==(value,total) and (p['control']=='pause')==playing,p
                results.append({'player':name,'value':value,'playing':playing,'passed':True})
            except Exception as exc:
                saved=f.player_clock_templates.get(name);details={'player':name,'value':value,'error':str(exc),'reason':f.visual_read_reason}
                if saved:
                    atlas={c:list(ts) for c,ts in saved['atlas'].items()}
                    for profile in saved.get('profiles',[]) or getattr(f,'verified_visual_profiles',[]):
                        for c,ts in profile['atlas'].items():atlas.setdefault(c,[]).extend(ts)
                    parts=glyphs(f.picture(),saved['timer'])
                    details['timer_box']=list(map(int,saved['timer']))
                    details['glyphs']=[{'shape':list(t.shape),'matches':[c for c,ts in atlas.items() if any(np.array_equal(t,v) for v in ts)]} for t in parts]
                results.append(details);(out/'report.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8');raise
    (out/'report.json').write_text(json.dumps({'steps':results,'supplement_scans':getattr(f,'player_supplement_scans',0),'passed':True},indent=2))
    print('PASS',len(results),'supplements',getattr(f,'player_supplement_scans',0))
if __name__=='__main__':main()
