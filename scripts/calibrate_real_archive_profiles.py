"""Calibrate only from genuine archived screenshots / original video frames.

Training timestamps are disjoint from validation timestamps. No controls,
timers, labels, selections or waveforms are drawn into the source images.
"""
import json,sys,time,hashlib
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'artifacts/real_archive_acceptance';OUT.mkdir(exist_ok=True)
TRAIN=[52.5,55.5,58.5,61.5,64.5,67.5,70.5,73.5,76.5,79.5,82.5,85.5,88.5,91.5,94.5,97.5,
       102.5,108.5,114.5,120.5,126.5,132.5,138.5,144.5,150.5,
       402.5,405.5,408.5,411.5,414.5,417.5,420.5,423.5,426.5,431.5,437.5,443.5,449.5,455.5]
HOLDOUT=[50.,53.,59.,65.,71.,77.,83.,89.,95.,98.,100.,106.,112.,118.,124.,130.,136.,142.,148.,152.,
         400.,404.,410.,416.,422.,427.,429.,433.,439.,445.,451.,456.,470.,480.]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    import cv2,numpy as np
    from vision import Detector
    from conversation_auto import player_rows
    from conversation_ocr import refine_timer_lines
    from player_clock_templates import teach
    from player_visual_profiles import button_mask,same,PATH
    audit=json.loads((ROOT/'artifacts/abt_nov5_video/video_audio_audit.json').read_text())
    video=Path(audit['video']);before=hashlib.sha256(video.read_bytes()).hexdigest()
    frames=OUT/'frames';frames.mkdir(exist_ok=True)
    capture=cv2.VideoCapture(str(video));manifest=[]
    for split,times in [('calibration',TRAIN),('validation',HOLDOUT)]:
        for second in times:
            dest=frames/f'{split}_{second:07.2f}.png'
            if not dest.exists():
                capture.set(cv2.CAP_PROP_POS_MSEC,second*1000);ok,image=capture.read()
                if not ok:raise RuntimeError('Cannot read original video at '+str(second))
                cv2.imwrite(str(dest),image)
            manifest.append({'split':split,'video_second':second,'path':str(dest.relative_to(ROOT)),
                             'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    capture.release()
    extra=[ROOT/'tests/fixtures/nov11_conversation_identity.png',ROOT/'tests/fixtures/nov11_conversation_players.png']
    live=ROOT/'artifacts/conversation_auto/20261112_121903_719702'
    extra += list(live.glob('player_supplement_[12]_A.png'))
    # Select genuine old captures carrying missing literal timer digits,
    # rather than adding synthetically drawn font samples.
    candidates=[]
    for folder in (ROOT/'artifacts/conversation_auto').iterdir():
        meta=folder/'last_observation.json';image_path=folder/'missing_player_observation.png'
        if not meta.exists() or not image_path.exists():continue
        try:
            data=json.loads(meta.read_text(encoding='utf-8'))
            digits=set(''.join(str(p.get('timer','')) for p in data.get('players',{}).values()))&set('0123456789')
            candidates.append((image_path,digits))
        except (ValueError,OSError):pass
    covered=set('01234578')
    for _ in range(3):
        if not candidates:break
        best=max(candidates,key=lambda x:len(x[1]-covered))
        if not best[1]-covered:break
        extra.append(best[0]);covered|=best[1];candidates.remove(best)
    paths=[ROOT/r['path'] for r in manifest if r['split']=='calibration']+extra
    detector=Detector();profiles=[];evidence=[];ocr_cache=OUT/'calibration_ocr';ocr_cache.mkdir(exist_ok=True)
    def conflict(a,b):
        return any(c!=d and any(same(x,y) for x in xs for y in ys) for c,xs in a.items() for d,ys in b.items())
    for path in paths:
        began=time.monotonic();image=cv2.imread(str(path))
        digest=hashlib.sha256(path.read_bytes()).hexdigest();cached=ocr_cache/(digest+'.json')
        if cached.exists():
            raw=json.loads(cached.read_text(encoding='utf-8'));lines=[(np.asarray(q),text,score) for q,text,score in raw]
        else:
            lines=refine_timer_lines(detector,image,detector.ui_lines(image,max_aspect=24))
            cached.write_text(json.dumps([(np.asarray(q).tolist(),text,float(score)) for q,text,score in lines],ensure_ascii=False),encoding='utf-8')
        players=player_rows(lines,image);sample={'source':str(path.relative_to(ROOT)),'players':players,'profiles':[]}
        for name,p in players.items():
            if name not in ('A','B'):continue
            flow=SimpleNamespace(identity=(),visual_profile_library=[],preferred_clock_threshold=220)
            teach(flow,image,p,lines)
            clock=getattr(flow,'player_clock_templates',{}).get(name)
            if clock is None or not clock['atlas']:continue
            atlas=clock['atlas'];mask=button_mask(image,p)
            controls=[] if mask is None else [(mask[0],'play' if p['control'].startswith('play ') else p['control'])]
            heights=[t.shape[0] for c,ts in atlas.items() if c.isdigit() for t in ts]
            height=int(np.median(heights)) if heights else 0
            candidates=[]
            for i,old in enumerate(profiles):
                common=set(atlas)&set(old['atlas'])&set('0123456789')
                matching=sum(any(same(x,y) for x in atlas[c] for y in old['atlas'][c]) for c in common)
                if matching>=2 and abs(height-old['height'])<=1 and clock.get('threshold',180)==old['threshold'] and not conflict(atlas,old['atlas']):candidates.append((matching,i))
            if candidates:index=max(candidates)[1];target=profiles[index]
            else:
                index=len(profiles);target={'height':height,'threshold':clock.get('threshold',180),'atlas':{},'controls':[],'sources':[]};profiles.append(target)
            for c,tiles in atlas.items():
                for tile in tiles:
                    variants=target['atlas'].setdefault(c,[])
                    if not any(same(tile,t) for t in variants):variants.append(tile.copy())
            for tile,label in controls:
                if not any(label==c and same(tile,t) for t,c in target['controls']):target['controls'].append((tile,label))
            target['sources'].append(str(path.relative_to(ROOT)));sample['profiles'].append(index)
        sample['seconds']=round(time.monotonic()-began,3);evidence.append(sample)
        (OUT/'calibration_progress.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
        print(path.name, list(players),'families',len(profiles),flush=True)
    existing=json.loads(PATH.read_text(encoding='utf-8'))
    backup=OUT/'profiles_before.json'
    if not backup.exists():backup.write_text(json.dumps(existing,indent=2),encoding='utf-8')
    keep=[p for p in existing['profiles'] if not p.get('native_archive')]
    for p in profiles:
        keep.append({'native_archive':True,'source':'unaltered genuine screenshots and original video calibration frames',
                     'height':p['height'],'sources':p['sources'],
                     'threshold':p['threshold'],
                     'atlas':{c:[t.astype(int).tolist() for t in ts] for c,ts in p['atlas'].items()},
                     'controls':[(t.astype(int).tolist(),c) for t,c in p['controls']]})
    from audio_lab.durable_io import write_json
    write_json(PATH,{'version':2,'profiles':keep})
    assert before==hashlib.sha256(video.read_bytes()).hexdigest()
    report={'video':str(video),'video_sha256':before,'source_unchanged':True,'frames':manifest,
            'native_profiles':[{'height':p['height'],'characters':sorted(p['atlas']),'controls':[c for _,c in p['controls']],
                                'sources':p['sources']} for p in profiles],
            'native_input':False,'source_pixels_redrawn':False,'calibration_validation_timestamps_disjoint':not(set(TRAIN)&set(HOLDOUT))}
    write_json(OUT/'calibration_report.json',report)
    print('Native profile families',len(profiles),flush=True)
if __name__=='__main__':main()
