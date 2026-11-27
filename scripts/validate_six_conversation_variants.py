"""Real saved audio inference, six forms, explicit local-only submission audit."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time,wave
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audio_lab.durable_io import write_json

CASES=[('five','20261117_114720_009786',None),
       ('four_narrator','20261114_163657_867983','20261114_163117_375188'),
       ('overall_dialogue','20261117_112306_326507',None),
       ('overall_narrator','20261114_150423_944179',None),
       ('reference_one','20261116_192824_242712',None),
       ('reference_two','20261117_121153_463160',None)]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case');parser.add_argument('--resume',action='store_true');parser.add_argument('--adaptive',action='store_true');parser.add_argument('--finalize-only',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/six_variant_gpu_validation')
    args=parser.parse_args()
    from model_process import configure_headless_model_errors
    configure_headless_model_errors()
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    output=args.output.resolve()
    archive=(ROOT/'artifacts/conversation_auto').resolve()
    if output==archive or output.is_relative_to(archive):
        parser.error('Output must be separate from the original recording archive')
    output.mkdir(parents=True,exist_ok=True)
    from audio_lab.audio_device_lock import reserve_audio_gpu
    from audio_lab.conversation_pipeline import run_for_question
    from audio_lab.reference_pipeline import run as reference_run
    results=[]
    cases=CASES+([('adaptive_two','20261117_114720_009786',None),('adaptive_one','20261117_114720_009786',None),('adaptive_source_one','20261117_114720_009786',None)] if args.adaptive else [])
    if args.case and not set(args.case.split(','))<=set(c[0] for c in cases):
        parser.error('Unknown case; use a listed real form or --adaptive subset')
    for name,saved,paired in cases:
        if args.case and name not in args.case.split(','):continue
        folder=output/name;folder.mkdir(exist_ok=True)
        prior=folder/'case_result.json'
        if args.resume and prior.exists():
            old=json.loads(prior.read_text(encoding='utf-8'))
            if old.get('state')=='passed':
                valid=name.startswith('reference')
                if not valid:
                    try:
                        cached=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
                        if cached.get('five_field_review'):
                            from audio_lab.five_field_review import load_review
                        else:
                            from audio_lab.overall_delivery_review import load_review
                        valid=load_review(folder,cached) is not None
                    except (OSError,ValueError):valid=False
                if valid:results.append(old);continue
        source=ROOT/'artifacts/conversation_auto'/saved
        source_folders=[source]+([ROOT/'artifacts/conversation_auto'/paired] if paired else [])
        originals={p:hashlib.sha256(p.read_bytes()).hexdigest()
                   for original in source_folders for p in original.iterdir()
                   if p.is_file() and p.suffix.lower() in ('.wav','.json')}
        for filename in ('A.wav','B.wav','Reference1.wav','Reference2.wav','identity.json',
                         'task_variant.json','question_instructions.json','rationale_transcript_observation.json',
                         'A_playback.json','B_playback.json'):
            if (source/filename).exists():shutil.copy2(source/filename,folder/filename)
        if paired:
            paired_source=ROOT/'artifacts/conversation_auto'/paired
            for filename in ('question_instructions.json','rationale_transcript_observation.json'):
                if (paired_source/filename).exists():shutil.copy2(paired_source/filename,folder/filename)
            assert json.loads((folder/'identity.json').read_text())==json.loads((paired_source/'identity.json').read_text())
            cache=json.loads((source/'rating_form_cache.json').read_text(encoding='utf-8'))
            instructions=json.loads((folder/'question_instructions.json').read_text(encoding='utf-8'))
            instructions['single_narrator']=cache.get('single_narrator') is True
            write_json(folder/'question_instructions.json',instructions)
        if name.startswith('reference'):
            from audio_lab.speaker_verification import BACKEND
            settings=json.loads((folder/'task_variant.json').read_text(encoding='utf-8'))
            settings['identity_backend']=BACKEND
            settings['gpu_required']=True
            write_json(folder/'task_variant.json',settings)
        if name.startswith('adaptive'):
            instructions=json.loads((folder/'question_instructions.json').read_text(encoding='utf-8'))
            required={'adaptive_two':['naturalness','overall'],'adaptive_one':['naturalness'],
                      'adaptive_source_one':['human_a']}[name]
            instructions['required_keys']=required
            instructions['rating_items']=[r for r in instructions['rating_items'] if r['key'] in required]
            instructions['rationale_required']='overall' in required
            instructions['validation_fixture_derived_from_full_original']=True
            write_json(folder/'question_instructions.json',instructions)
        durations={}
        for p in folder.glob('*.wav'):
            with wave.open(str(p)) as wav:durations[p.stem]=wav.getnframes()/wav.getframerate()
        row={'case':name,'source_folder':str(source),'recording_seconds':durations,
             'derived_subset_fixture':name.startswith('adaptive'),
             'real_website_submission':False,'state':'running'}
        if args.finalize_only and prior.exists():
            old=json.loads(prior.read_text(encoding='utf-8'))
            row['initial_model_seconds']=old.get('initial_model_seconds',old.get('model_seconds'))
            row['cached_gpu_audio_notes_reused']=not name.startswith('reference')
        write_json(prior,row)
        try:
            started=time.monotonic()
            with reserve_audio_gpu(timeout=1200):
                if args.finalize_only and not name.startswith('reference'):
                    from audio_lab.overall_delivery_review import complete_cached
                    model=complete_cached(folder,'cuda')
                else:model=reference_run(folder) if name.startswith('reference') else run_for_question(folder)
            row['model_seconds']=time.monotonic()-started
            if args.finalize_only:row['finalize_seconds']=row['model_seconds']
            report=folder/('reference_result.json' if name.startswith('reference') else 'conversation_review.json')
            if name.startswith('reference'):
                # This module also imports cv2; validate the actual production
                # gate in the UI runtime together with form replay below.
                row['gpu_device']=model.get('device')
                assert row['gpu_device']=='cuda',model.get('runtime')
                row['answers']={'speaker':model['judgment']}
            else:
                row['gpu_device']=json.loads((folder/'audio_model_runtime.json').read_text())['model_device']
                assert row['gpu_device'].startswith('cuda')
                row['answers']={k:v['judgment'] for k,v in model['judgments'].items() if v['judgment']!='Unknown'}
            cmd=[str(ROOT/'.venv/Scripts/python.exe'),'-c',
                 "import json;from audio_lab.replay_conversation_form import replay_form; r=replay_form("+repr(str(report))+");print(json.dumps({k:r.get(k) for k in ['state','recognition_seconds','fill_rationale_submit_seconds','simulated_submit_count','rationale_readback_verified','real_submission']},ensure_ascii=True))"]
            ui_started=time.monotonic()
            completed=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=240,
                                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            (folder/'form_replay.log').write_text(completed.stdout+'\n'+completed.stderr,encoding='utf-8')
            if completed.returncode:raise RuntimeError('Form replay failed: '+completed.stderr[-1500:])
            form=json.loads(completed.stdout.strip().splitlines()[-1]);row.update(form=form,form_wall_seconds=time.monotonic()-ui_started)
            assert form['state']=='passed' and form['simulated_submit_count']==1
            row['state']='passed'
        except Exception as exc:
            row.update(state='failed',error=str(exc))
        row['source_unchanged']=all(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==digest
                                    for p,digest in originals.items())
        if not row['source_unchanged']:
            row.update(state='failed',error='Original saved evidence changed during validation')
        write_json(prior,row);results.append(row)
        write_json(output/'summary.json',results)
        print(json.dumps(row,ensure_ascii=True),flush=True)
    write_json(output/'summary.json',results)
    if not results or any(row.get('state')!='passed' for row in results):
        raise SystemExit(1)

if __name__=='__main__':main()
