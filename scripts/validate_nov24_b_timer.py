"""Offline evidence replay; source WAV/journal remain untouched, no UI input."""
import hashlib,json,sys,wave
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from vision import Detector,Target
from playback import read_players,RoundTracker,Reading

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'audio_lab/sessions/integrated_session_20261124_113124_661112'
OUT=ROOT/'artifacts/nov24_b_timer_validation'

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',action='store_true')
    parser.add_argument('--form',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    source_hashes={name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()
                   for name in ('whole.wav','timeline.jsonl','session.json')}
    d=Detector();target={'B':Target('B',(1020,404,80,20),(1002,544,25,26),'locked',1)}
    origin=cv2.imread(str(SOURCE/'timer_unreadable_B.png'))
    end=cv2.imread(str(ROOT/'artifacts/session_20261124_113124_661112/playback_stall_unresponsive.png'))
    start=read_players(d,origin,target)['B'];finish=read_players(d,end,target)['B']
    assert (start.state,start.current,start.total)==('active',0,28)
    assert (finish.state,finish.current,finish.total)==('idle',28,28)
    tracker=RoundTracker(('B',))
    tracker.observe({'B':start},0)
    # Deliberately unreadable intermediate digits must not trigger a stall
    # once the real origin/duration are established. Two endpoint polls are
    # virtual replay frames, not fabricated additions to the source journal.
    for at in range(1,28):tracker.observe({'B':Reading('active')},at)
    tracker.observe({'B':finish},28)
    assert tracker.observe({'B':finish},28.5)
    # Independently inspect quiet PCM boundaries near the observed transitions.
    with wave.open(str(SOURCE/'whole.wav')) as audio:
        rate=audio.getframerate();channels=audio.getnchannels()
        samples=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').reshape(-1,channels)
    step=round(rate*.02)
    levels=np.array([np.max(np.abs(samples[i:i+step].astype(float))) for i in range(0,len(samples),step)])
    quiet=levels<150
    starts=np.flatnonzero(np.diff(np.r_[False,quiet,False].astype(int))==1)*step/rate
    stops=np.flatnonzero(np.diff(np.r_[False,quiet,False].astype(int))==-1)*step/rate
    gaps=[(float(a),float(b)) for a,b in zip(starts,stops) if b-a>=.15]
    leading=next(g for g in gaps if g[0]==0)
    boundary=[g for g in gaps if 32<=g[0]<=34]
    trailing=[g for g in gaps if g[0]>59 and g[1]>=len(samples)/rate-.05]
    assert len(boundary)==len(trailing)==1
    a=max(0,leading[1]-.05);b=sum(boundary[0])/2;c=trailing[0][0]+.05
    bounds={'A':[a,b],'B':[b,c]}
    for name,(left,right) in bounds.items():
        expected=27 if name=='A' else 28
        assert abs(right-left-expected)<=1.75
        with wave.open(str(OUT/(name+'.wav')),'wb') as out:
            out.setnchannels(channels);out.setsampwidth(2);out.setframerate(rate)
            out.writeframes(samples[round(left*rate):round(right*rate)].tobytes())
    manifest={'player_order':['A','B'],'task_type':'ab_only','bounds_seconds':bounds,
              'complete_confirmed':False,'boundary_method':'offline audited saved origin/end pixels + PCM quiet gaps',
              'note':'Offline evidence-derived clips, not rewritten original playback observations.'}
    (OUT/'clip_manifest.json').write_text(json.dumps(manifest,indent=2))
    (OUT/'task_context.json').write_text((SOURCE/'task_context.json').read_text(encoding='utf-8'),encoding='utf-8')
    (OUT/'session.json').write_text((SOURCE/'session.json').read_text(encoding='utf-8'),encoding='utf-8')
    report={'origin_timer':[start.current,start.total],'end_timer':[finish.current,finish.total],
            'playback_tracker_completed':True,'bounds_seconds':bounds,'source_hashes':source_hashes,
            'source_unchanged':all(hashlib.sha256((SOURCE/n).read_bytes()).hexdigest()==v for n,v in source_hashes.items()),
            'desktop_input_sent':False,'online_submission':False}
    (OUT/'replay_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    if args.models:
        from audio_lab.pipeline import run_stage,merge_stage_reports
        from audio_lab.decision_engine import build_decisions
        stages=[('naturalness','naturalness_trial.py',['--responses-only']),
                ('asr','evaluate_clips.py',['--stage','asr']),
                ('quality','evaluate_clips.py',['--stage','quality'])]
        timings={}
        for name,script,options in stages:
            seconds,error=run_stage(OUT,name,script,options)
            if error:raise RuntimeError(name+': '+error)
            timings[name]=seconds
        merge_stage_reports(OUT,manifest,[s[0] for s in stages])
        decisions=build_decisions(OUT)
        (OUT/'model_validation.json').write_text(json.dumps(decisions,ensure_ascii=False,indent=2),encoding='utf-8')
        report['real_model_stage_seconds']=timings
        (OUT/'replay_report.json').write_text(json.dumps(report,indent=2))
    if args.form:
        from replay_nov24_overall_form import main as replay_form
        replay_form()
if __name__=='__main__':main()
