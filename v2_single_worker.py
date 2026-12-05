"""Owned v2 worker; never changes the baseline audio entry point."""
import os,sys
os.environ['AUTOHELPER_WORKFLOW_V2']='1'

def collect_notes(folder,runner=None):
    import subprocess,time,json
    from pathlib import Path
    from resource_limits import worker_environment,limited_command
    from audio_lab.durable_io import write_json
    folder=Path(folder);began=time.monotonic()
    env=worker_environment();env['AUTOHELPER_V2_AUDIO_CHILD']='1'
    command=limited_command([sys.executable,'-m','v2_single_worker',str(folder),'--audio-only'])
    try:
        (runner or subprocess.run)(command,env=env,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    except subprocess.CalledProcessError as exc:
        details=folder/'v2_audio_child_error.json'
        error=json.loads(details.read_text(encoding='utf-8')) if details.exists() else {'error':str(exc)}
        write_json(folder/'v2_audio_stage_exit.json',{'audio_child_exited':True,'exit_code':exc.returncode,
            'wall_seconds':time.monotonic()-began,'error':error,'text_started_after_audio_exit':False})
        write_json(folder/'analysis_progress.json',{'phase':'failed','state':'audio_child_failed','error':error})
        raise
    write_json(folder/'v2_audio_stage_exit.json',{'audio_child_exited':True,'exit_code':0,
        'wall_seconds':time.monotonic()-began,'exited_at':time.time(),'text_started_after_audio_exit':True,
        'coordinator_cuda_initialized':bool('torch' in sys.modules and sys.modules['torch'].cuda.is_initialized())})
    return json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('--cached',action='store_true');p.add_argument('--audio-only',action='store_true');args=p.parse_args()
    from model_process import configure_headless_model_errors
    configure_headless_model_errors()
    if args.audio_only:
        if os.environ.get('AUTOHELPER_V2_AUDIO_CHILD')!='1':raise RuntimeError('Audio child requires coordinator ownership')
        from v2_joint_audio_notes import run
        try:run(args.folder)
        except Exception as exc:
            from pathlib import Path
            from audio_lab.durable_io import write_json
            write_json(Path(args.folder)/'v2_audio_child_error.json',{'error':str(exc),'type':type(exc).__name__})
            raise
        return
    from v2_single_comparison import install,uninstall,finalize
    from audio_lab.audio_device_lock import reserve_audio_gpu
    from resource_limits import apply_process_limits,worker_environment,process_slot,ROOT
    from contextlib import nullcontext
    os.environ.update(worker_environment());apply_process_limits()
    inherited=os.environ.get('AUTOHELPER_MODEL_SLOT_PID')
    install()
    try:
        with nullcontext() if inherited else process_slot(ROOT/'artifacts/model_pipeline.lock'):
            if not inherited:os.environ['AUTOHELPER_MODEL_SLOT_PID']=str(os.getpid())
            with reserve_audio_gpu():
                if args.cached:
                    import json
                    from pathlib import Path
                    result=json.loads((Path(args.folder)/'conversation_review.json').read_text(encoding='utf-8'))
                else:result=collect_notes(args.folder)
                finalize(args.folder,result)
    finally:uninstall()

if __name__=='__main__':main()
