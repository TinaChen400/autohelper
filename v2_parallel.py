"""Launch audio analysis before cooperative foreground form discovery."""
import json,subprocess,time,hashlib
from pathlib import Path
from v2_policy import recognize

def prestart(flow,cached=False):
    root=Path(__file__).resolve().parent
    saved=flow.folder/'last_observation.json'
    if not saved.exists():saved=flow.folder/'v2_initial_observation.json'
    observed=json.loads(saved.read_text(encoding='utf-8'))
    lines=observed.get('lines',[])
    if not recognize(' '.join(row.get('text','') for row in lines))['accepted']:
        initial=flow.folder/'v2_initial_observation.json'
        if initial.exists():observed=json.loads(initial.read_text(encoding='utf-8'));lines=observed.get('lines',[])
        if not recognize(' '.join(row.get('text','') for row in lines))['accepted']:
            raise RuntimeError('v2 听评启动前未达到 60% 题型组合匹配，保留现场。')
    scan=getattr(flow,'v2_scan_report',None)
    if scan and scan['recognition']['accepted']:
        observed['lines']=[line for view in scan['views'] for line in view['observed_lines']]
    from v2_legacy_capture import measured_coverage
    observed.update(identity=list(flow.identity),v2_provisional_profile=True,
                    coverage={name:measured_coverage(flow.folder,name,flow.identity) for name in 'AB'})
    (flow.folder/'v2_live_gpu_handoff.json').write_text(json.dumps({'identity':dict(flow.identity)}),encoding='utf-8')
    if getattr(flow,'v2_scan_report',{}).get('fast_start'):
        (flow.folder/'v2_wait_for_actual_form.json').write_text(json.dumps({'identity':dict(flow.identity)}),encoding='utf-8')
    # This is actual observed text, never fabricated completed form evidence.
    (flow.folder/'v2_analysis_observation.json').write_text(json.dumps(observed,ensure_ascii=False),encoding='utf-8')
    (flow.folder/'rationale_transcript_observation.json').write_text(json.dumps(observed,ensure_ascii=False),encoding='utf-8')
    from resource_limits import worker_environment,limited_command
    log=(flow.folder/'judge.log').open('w',encoding='utf-8')
    command=[str(root/'audio_lab/.venv_gpu/Scripts/python.exe'),'-m','v2_single_worker',str(flow.folder)]
    if cached:command.append('--cached')
    # The coordinator must not initialize Torch/CUDA. Only its audio child
    # uses the resource wrapper, then exits before the text model is loaded.
    try:flow.v2_prestarted_process=subprocess.Popen(command,cwd=root,env=worker_environment(),stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    finally:log.close()
    flow.v2_model_started=time.monotonic()
    flow.log('parallel_analysis_started',pid=flow.v2_prestarted_process.pid,form_confirmation_pending=True)
