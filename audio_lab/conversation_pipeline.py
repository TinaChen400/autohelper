"""Local source evidence followed by independent conversation audio review."""
import argparse
import json
from pathlib import Path
import sys
import subprocess
import time
import wave
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.durable_io import write_json


def acoustic_timeout(folder):
    """Bound CPU ASR by the complete A/B input duration, not short clips."""
    duration=0.
    for name in ('A','B'):
        try:
            with wave.open(str(Path(folder)/(name+'.wav'))) as audio:
                duration+=audio.getnframes()/audio.getframerate()
        except (OSError,wave.Error):
            return 240
    return min(240,max(100,round(40+duration*.8)))


def run(folder,*,best_effort=False):
    from audio_lab.source_detector_compare import score
    from audio_lab.local_conversation_review import review
    folder=Path(folder)
    started=time.monotonic();timings={}
    root=Path(__file__).resolve().parents[1]
    from audio_lab.paired_delivery_review import eligible
    delivery_only=eligible(folder)
    def acoustic_work():
        began=time.monotonic()
        gpu=root/'audio_lab/.venv_gpu/Scripts/python.exe'
        cpu=root/'audio_lab/.venv/Scripts/python.exe'
        runtimes=[gpu,cpu] if gpu.exists() else [cpu]
        with (folder/'acoustic_evidence.log').open('w',encoding='utf-8') as log:
            for runtime in runtimes:
                try:
                    from resource_limits import limited_command,worker_environment
                    subprocess.run(limited_command([str(runtime),
                        str(root/'audio_lab/audit_acoustic_evidence.py'),'--folder',str(folder),'--originals-only','--with-conversation-context',
                        '--asr-device','auto' if runtime==gpu else 'cpu']),env=worker_environment(),
                        stdout=log,stderr=subprocess.STDOUT,check=True,timeout=acoustic_timeout(folder),
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    break
                except (OSError,subprocess.SubprocessError):
                    if runtime==cpu:raise
                    print('GPU acoustic runtime failed; retrying original CPU path.',file=log,flush=True)
        return json.loads((folder/'acoustic_evidence.json').read_text(encoding='utf-8')),round(time.monotonic()-began,3)
    write_json(folder/'analysis_progress.json',{'phase':'local_source_evidence'})
    detectors=({'state':'not_requested_for_delivery_only','models':{}} if delivery_only
               else score(folder,model_names=('pella',)))
    timings['source_seconds']=round(time.monotonic()-started,3)
    write_json(folder/'source_evidence_ready.json',detectors)
    write_json(folder/'analysis_progress.json',{'phase':'local_acoustic_evidence'})
    try:acoustic,timings['acoustic_seconds']=acoustic_work()
    except (OSError,subprocess.SubprocessError,json.JSONDecodeError) as exc:
        acoustic={'state':'unavailable','error':str(exc)}
        write_json(folder/'acoustic_evidence_error.json',acoustic)
    timings['source_and_acoustics_parallel']=False
    if acoustic.get('state')!='complete':
        raise RuntimeError('声学分析未完成，录音已保留；详情：'+str(acoustic.get('error','查看 acoustic_evidence.log')))
    from audio_lab.conversation_passage_evidence import review as review_passages
    passage_started=time.monotonic()
    passage_evidence=review_passages(folder,acoustic)
    timings['localized_passage_seconds']=round(time.monotonic()-passage_started,3)
    timings['additional_comment_ASR_passes']=0
    write_json(folder/'analysis_progress.json',{'phase':'conversation_review'})
    review_started=time.monotonic()
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    from audio_lab.independent_conversation_assessment import qualified_fallback
    fallback=qualified_fallback(root)
    write_json(folder/'independent_fallback_status.json',{'enabled':fallback,
        'scope':'controlled_degradation_screened_draft_candidates_not_auto_submit'})
    review_options={'independent_fallback':fallback}
    if best_effort:review_options['best_effort']=True
    result=review(folder,**review_options)
    timings['review_seconds']=round(time.monotonic()-review_started,3)
    result['acoustic_evidence']=acoustic
    result['source_evidence']=detectors
    from audio_lab.source_policy import apply_profile
    from audio_lab.source_activity import speech_evidence,guard_candidate
    from audio_lab.conversation_judge import audio_input
    profile_path=Path(__file__).resolve().parent/'models/source-detectors/pella/source_policy.json'
    profile=json.loads(profile_path.read_text(encoding='utf-8')) if profile_path.exists() else {}
    assessed=({'state':'not_requested','candidates':{}} if delivery_only else apply_profile(detectors,profile))
    result['source_validation']={'omni_source_eligible':False,'pella':assessed['state'],
        'production_validated':False,'heldout_metrics':profile.get('heldout_metrics'),
        'reason':'Only development-controlled source candidates; original A/B never enter threshold fitting.'}
    result['source_candidates']={}
    for name in ('A','B'):
        item=result['judgments']['human_'+name.lower()]
        item['audio_model_candidate']=item['judgment']
        candidate=assessed.get('candidates',{}).get(name,{'judgment':'Unknown','reason':'source_profile_unqualified'})
        candidate=guard_candidate(candidate,speech_evidence(audio_input(folder/(name+'.wav'))))
        result['source_candidates'][name]=candidate
        item.update(judgment={'human':'真人','AI':'AI'}.get(candidate['judgment'],'Unknown'),
            uncertainty='high' if candidate['judgment']=='Unknown' else 'screened_candidate',
            reason=candidate['reason'],source='pella_with_local_speech_activity_guard')
    from audio_lab.conversation_quality_status import quality_status
    result['quality_validation']=quality_status(root)
    quality_keys=tuple(result.get('required_quality_keys',('responsiveness','naturalness','overall')))
    required=quality_keys if delivery_only else quality_keys+('human_a','human_b')
    complete=result['auditory_control_passed'] and all(result['judgments'][key]['judgment']!='Unknown' for key in required)
    result['preference_scope']='spoken_delivery_only' if delivery_only else 'legacy_conversation_rubric'
    validated=bool(complete and result['quality_validation']['qualified']
        and result.get('reasoner_model')==result['quality_validation']['model_name']
        and result.get('reasoner_digest')==result['quality_validation']['model_digest'])
    result.update(state='ready' if validated else 'candidate_ready' if complete else 'uncertain',
        validated_for_live_auto_submit=validated)
    if result['judgments']['overall']['judgment']!='Unknown' and passage_evidence.get('observations'):
        comment_started=time.monotonic()
        try:
            from conversation_comment_writer import generate
            generate(folder,result,{'overall':result['judgments']['overall']['judgment']})
            timings['grounded_comment']='verified'
        except ValueError as exc:
            timings['grounded_comment']='unavailable'
            write_json(folder/'grounded_comment_pipeline_failure.json',{'reason':str(exc),'technical_fallback_allowed':False})
        timings['comment_seconds']=round(time.monotonic()-comment_started,3)
    write_json(folder/'conversation_review.json',result)
    write_json(folder/'analysis_progress.json',{'phase':'complete','state':result['state']})
    timings['total_seconds']=round(time.monotonic()-started,3)
    timings['excludes_web_playback_and_replay']=True
    write_json(folder/'pipeline_timing.json',timings)
    return result


def run_for_question(folder,*,best_effort=False,direct_audio_notes=False):
    from conversation_task_profile import delivery_profile
    observed_path=Path(folder)/'rationale_transcript_observation.json'
    try:observed=json.loads(observed_path.read_text(encoding='utf-8'))
    except (OSError,ValueError):observed={}
    try:
        instructions=json.loads((Path(folder)/'question_instructions.json').read_text(encoding='utf-8'))
        identity=json.loads((Path(folder)/'identity.json').read_text(encoding='utf-8'))
        if instructions.get('schema_guard_complete') is True and instructions.get('identity')==identity:
            observed=instructions
    except (OSError,ValueError):pass
    from conversation_schema import observed_profile
    try:bound_identity=json.loads((Path(folder)/'identity.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):bound_identity=None
    # A complete native inventory outranks any title/transcript heuristic.
    if observed_profile(observed,bound_identity) is not None:
        from audio_lab.direct_delivery_notes import run as notes
        if best_effort:return notes(folder,allow_low_confidence_preference=True)
        return notes(folder)
    if delivery_profile(observed.get('lines',[])) is not None:
        from audio_lab.direct_delivery_notes import run as notes
        if best_effort:return notes(folder,allow_low_confidence_preference=True)
        return notes(folder)
    from audio_lab.direct_delivery_notes import supplementary_profile
    try:identity=json.loads((Path(folder)/'identity.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):identity=None
    verified=supplementary_profile(observed,identity)
    if verified is None:
        from conversation_schema import observed_profile
        verified=observed_profile(observed,identity)
    if verified:
        from audio_lab.direct_delivery_notes import run as notes
        if best_effort:return notes(folder,allow_low_confidence_preference=True)
        return notes(folder)
    result=run(folder,best_effort=best_effort)
    # These explicitly observed multi-field variants keep their source
    # and interaction assessments; add direct listening evidence for review.
    from audio_lab.direct_delivery_notes import supplementary_profile
    try:identity=json.loads((Path(folder)/'identity.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):identity=None
    # UI discovery can finish while the audio workers are running.
    # Re-read only an identity-bound complete schema before routing notes.
    try:
        latest=json.loads((Path(folder)/'question_instructions.json').read_text(encoding='utf-8'))
        if latest.get('schema_guard_complete') is True and latest.get('identity')==identity:
            observed=latest
    except (OSError,ValueError):pass
    if supplementary_profile(observed,identity) is not None:
        from audio_lab.direct_delivery_notes import run as notes
        supplement=notes(folder,supplementary=True)
        result.update(audio_notes=supplement['audio_notes'],direct_audio_listening=True,
                      validated_for_live_auto_submit=False)
        write_json(Path(folder)/'conversation_review.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path)
    parser.add_argument('--best-effort',action='store_true')
    parser.add_argument('--direct-audio-notes',action='store_true',help='Current delivery variant: agent-assisted notes only, no vote')
    args=parser.parse_args()
    try:
        from audio_lab.audio_device_lock import reserve_audio_gpu
        write_json(args.folder/'analysis_progress.json',{'phase':'waiting_for_audio_gpu'})
        with reserve_audio_gpu():
            result=run_for_question(args.folder,best_effort=args.best_effort,direct_audio_notes=args.direct_audio_notes)
        print(json.dumps(result,ensure_ascii=True,indent=2))
    except Exception as exc:
        write_json(args.folder/'pipeline_failure.json',{'error':str(exc),'type':type(exc).__name__})
        raise
