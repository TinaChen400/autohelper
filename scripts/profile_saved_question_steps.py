"""Time the latest saved question with real OCR/models and no desktop input."""
import hashlib,json,shutil,sys,time
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
SOURCE=ROOT/'audio_lab/sessions/integrated_session_20261124_125608_083581'
PICTURE=ROOT/'artifacts/session_20261124_125608_083581/chain_end_1795524989552057200.png'
OUT=ROOT/'artifacts/step_profile_125608'

def main():
    import random
    import cv2
    from vision import Detector
    from audio_lab.segment_session import segment
    from audio_lab.pipeline import run_stage,merge_stage_reports
    from audio_lab.decision_engine import build_decisions
    from human_mouse import english_typing_plan
    import legacy_rationale,justification_content,localized_justification
    from scripts.replay_nov24_overall_form import main as replay
    OUT.mkdir(exist_ok=True)
    names=('whole.wav','timeline.jsonl','session.json','capture_status.json','task_context.json')
    hashes={name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in names}
    for name in names:shutil.copy2(SOURCE/name,OUT/name)
    for name in ('end_frame_confirmation.json','capture_end_frame.png','origin_page.png'):
        if (SOURCE/name).exists():shutil.copy2(SOURCE/name,OUT/name)
    timings={};details={}
    def timed(name,function,*args,**kwargs):
        started=time.monotonic()
        try:return function(*args,**kwargs)
        finally:timings[name]=round(time.monotonic()-started,6)
    image=cv2.imread(str(PICTURE))
    detector=Detector()
    targets,issues,_=timed('startup_locate_players',detector.detect,image)
    marker=timed('startup_read_question_id',detector.read_question_marker,image,fresh=True)
    assert dict(marker)==dict(json.loads((SOURCE/'session.json').read_text(encoding='utf-8'))['question_marker'])
    manifest=timed('validate_pcm_and_segment',segment,OUT)
    stages=[('naturalness','naturalness_trial.py',['--responses-only']),
            ('asr','evaluate_clips.py',['--stage','asr']),
            ('quality','evaluate_clips.py',['--stage','quality'])]
    for name,script,options in stages:
        seconds,error=run_stage(OUT,name,script,options)
        timings['fresh_model_'+name]=round(seconds,6)
        print(json.dumps({'phase':name,'seconds':seconds,'error':error}),flush=True)
        if error:raise RuntimeError(error)
    merge_stage_reports(OUT,manifest,[s[0] for s in stages])
    decisions=timed('build_model_choice',build_decisions,OUT)
    (OUT/'model_validation.json').write_text(json.dumps(decisions,ensure_ascii=False,indent=2),encoding='utf-8')
    # Nested timings below are parts of the writer total, not additive stages.
    def instrument(name,function):
        def wrapped(*args,**kwargs):
            started=time.monotonic()
            try:return function(*args,**kwargs)
            finally:
                entry=details.setdefault(name,{'calls':0,'seconds':0.0})
                entry['calls']+=1;entry['seconds']+=time.monotonic()-started
        return wrapped
    with ExitStack() as stack:
        for module,name,label in (
            (legacy_rationale,'locate','locate_field'),
            (legacy_rationale,'field_text','read_placeholder_or_final_text'),
            (justification_content,'brief_reason','generate_reason'),
            (localized_justification,'load_localized_evidence','load_cached_delivery_evidence')):
            stack.enter_context(patch.object(module,name,instrument(label,getattr(module,name))))
        replay(OUT,PICTURE)
    form=json.loads((OUT/'form_replay_report.json').read_text(encoding='utf-8'))
    text=form['rationale']
    typing={}
    for quick in (False,True):
        lead,plan=english_typing_plan(text,random.Random(1),quick=quick)
        typing['quick' if quick else 'old_slow']=round(lead+sum(a+b for a,b in plan),6)
    historical=json.loads((SOURCE/'pipeline_status.json').read_text(encoding='utf-8'))
    report={'source_question':SOURCE.name,'question_marker':dict(marker),
        'real_ocr_and_fresh_models':True,'desktop_input_sent':False,'online_verified':False,
        'timings_seconds':timings,'form_replay':form,'writer_substeps_inclusive':details,
        'typing_schedule_estimates_seconds_not_waited':typing,
        'recorded_clip_lengths_seconds':{n:round(b-a,3) for n,(a,b) in manifest['bounds_seconds'].items()},
        'historical_model_timings':historical.get('stage_timings'),
        'source_hashes':hashes,'source_unchanged':all(hashlib.sha256((SOURCE/n).read_bytes()).hexdigest()==v for n,v in hashes.items()),
        'notes':['Form preparation can overlap model inference in production; these measurements are sequential.',
                 'Virtual painting/input and skipped waits are not remote network measurements.',
                 'Writer substeps are nested in the form total; do not sum them again.']}
    assert report['source_unchanged'] and form['rationale_verified']
    (OUT/'step_profile.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'timings':timings,'form':form['timings_seconds'],'typing_estimate':typing,
                      'report':str(OUT/'step_profile.json')},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
