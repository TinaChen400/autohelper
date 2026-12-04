"""Actual saved incidents, production GPU worker, no desktop input."""
import argparse
import hashlib
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def prepare():
    import cv2
    from vision import Detector
    from reference_delivery import SCENE,VARIANT,read_context
    from audio_lab.durable_io import write_json
    root=ROOT/'artifacts/dec02_five_level_validation';root.mkdir(parents=True,exist_ok=True)
    cases=(('scene','20261202_080457_768143',SCENE),('reference','20261202_081020_916659',VARIANT))
    for name,stamp,variant in cases:
        source=ROOT/'audio_lab/sessions'/('integrated_session_'+stamp)
        target=root/name;target.mkdir(exist_ok=True)
        session=json.loads((source/'session.json').read_text(encoding='utf-8'))
        session['question_variant']=variant
        write_json(target/'session.json',session)
        names=(*session['player_order'],'task_context','clip_manifest')
        paths=[(source/(n+'.wav' if n in session['player_order'] else n+'.json')) for n in names]
        for path in paths:shutil.copy2(path,target/path.name)
        image_path=ROOT/'artifacts'/('session_'+stamp)/'initial.png'
        shutil.copy2(image_path,target/'initial.png')
        before=time.monotonic()
        if variant==SCENE:
            detector=Detector();detector.player_layouts=[];image=cv2.imread(str(image_path))
            began=time.monotonic();targets,issues,seconds=detector.detect(image)
            locate=time.monotonic()-began
            if set(targets)!={'A','B'}:raise RuntimeError('Saved scene players not recognized')
            context=read_context(detector,image,targets,variant,target)
            if 'mustard' not in context['scene'].lower() or 'never change' not in context['target_text'].lower():
                raise RuntimeError('Saved scene/line mismatch')
            write_json(target/'startup_replay.json',{'player_location_seconds':locate,
                'structure_path':detector.last_structure_path,'context_and_location_seconds':time.monotonic()-before,
                'target_text':context['target_text'],'scene':context['scene'],'desktop_input_sent':False})
        write_json(target/'origin.json',{'scope':'offline production replay of an actual retained incident',
            'recording_source':str(source),'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'no_desktop_input':True,'original_recordings_preserved':True})
    return root


def validate(root,cases):
    from reference_delivery import analyze,load_result,VARIANT
    from audio_lab.comparison_record import ComparisonRecord
    from audio_lab.durable_io import write_json
    report={'scope':'offline actual-incident inference; no desktop input','desktop_input_sent':False,'cases':[]}
    for name in cases:
        folder=root/name
        session=json.loads((folder/'session.json').read_text(encoding='utf-8'))
        flow=SimpleNamespace(audio_folder=folder,five_level_task=session['question_variant'],
            event=threading.Event(),analysis_done=threading.Event(),chain_finished_at=time.monotonic(),
            stop_audio=lambda:None,log=lambda *a,**kw:None,
            comparison_record=ComparisonRecord(folder))
        analyze(flow)
        result=load_result(folder)
        case={'name':name,'choice':result['choice'],'rationale':result['rationale'],
              'fresh_audio_inference':True,'model_device':result['model_device'],
              'model_seconds':result['elapsed_seconds'],'model_load_seconds':result['model_load_seconds'],
              'analysis_wall_seconds_including_worker_wait':flow.comparison_record.data['model']['elapsed_seconds'],
              'binding':result['binding'],'submitted':False}
        if name=='scene':
            from scripts.replay_reference_delivery import main
            replay=main(folder,folder/'initial.png',variant=flow.five_level_task)
            case['form_replay']=replay
        report['cases'].append(case)
        report['passed']=len(report['cases'])==len(cases)
        report['validation_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        write_json(root/'report.json',report)
        print(json.dumps({k:v for k,v in case.items() if k not in ('binding','form_replay')},ensure_ascii=False),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--cases',nargs='+',default=['scene','reference'])
    args=parser.parse_args()
    root=prepare() if args.prepare else ROOT/'artifacts/dec02_five_level_validation'
    validate(root,args.cases)
