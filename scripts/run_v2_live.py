"""One-question v2 field test with durable logs and Escape cancellation."""
import argparse,os,sys,json,threading,time,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
sys.stderr.reconfigure(encoding='utf-8',errors='backslashreplace')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--hwnd',type=int,required=True)
    parser.add_argument('--submit',action='store_true');parser.add_argument('--resume',type=Path)
    parser.add_argument('--capture-resume',type=Path)
    parser.add_argument('--scan-resume',type=Path)
    parser.add_argument('--wait-for-focus',type=float,default=0)
    parser.add_argument('--diagnose-audio',action='store_true')
    args=parser.parse_args()
    os.environ['AUTOHELPER_WORKFLOW_V2']='1'
    from vision import Detector
    from conversation_v2 import ConversationV2
    from v2_handbook import record,exception
    from model_process import stop_owned_tree
    from assistant import windows,u
    from dynamic_app import foreground
    from v2_focus import activate as activate_remote_window
    candidates=[h for h,title in windows() if title=='KVMQ1']
    if args.hwnd not in candidates:
        record('stale_window_rejected',stage='bootstrap',old_hwnd=args.hwnd,candidates=candidates)
        raise RuntimeError('所选窗口已失效，需重新枚举，未发送网页输入。')
    # Use the app's existing verified activation path, not a guessed click.
    # Two Flutter windows share a title; prefer the one actually accepting focus.
    selected=None
    if args.wait_for_focus:
        deadline=time.monotonic()+args.wait_for_focus
        record('waiting_for_manual_focus',stage='bootstrap',candidates=candidates,timeout=args.wait_for_focus)
        while selected is None and time.monotonic()<deadline:
            candidates=[h for h,title in windows() if title=='KVMQ1']
            selected=next((h for h in candidates if foreground(h)),None)
            if selected is None:time.sleep(.1)
        if selected is None:raise RuntimeError('等待用户将远程窗口置前超时，未点击、录音或分析。')
    for handle in ([] if selected is not None else [args.hwnd,*[h for h in candidates if h!=args.hwnd]]):
        ready=foreground(handle) or activate_remote_window(handle)
        record('window_activation',stage='bootstrap',hwnd=handle,success=ready)
        if ready:selected=handle;break
    if selected is None:raise RuntimeError('原生激活未成功，未开始识别/录音/播放。')
    args.hwnd=selected
    event=threading.Event()
    signal.signal(signal.SIGINT,lambda *a:event.set())
    def send(kind,payload):
        if kind in ('status','conversation_phase','conversation_result'):
            print(json.dumps({'event':kind,'value':payload},ensure_ascii=False,default=str),flush=True)
    flow=ConversationV2(args.hwnd,Detector(),event,send,submit=args.submit,allow_candidate_auto_submit=True,background_listening=True)
    flow.direct_audio_review=True;flow.gpu_required=True
    flow.mouse.context_wait_seconds=10
    flow.mouse.reacquire_focus=lambda:activate_remote_window(args.hwnd)
    flow.mouse.reacquire_idle_seconds=1.2
    if args.resume:flow.resume_source=args.resume
    if args.capture_resume:flow.capture_resume_source=args.capture_resume
    if args.scan_resume:flow.scan_resume_source=args.scan_resume
    print(json.dumps({'folder':str(flow.folder),'hwnd':args.hwnd,'submit':args.submit}),flush=True)
    def cancellation():
        from assistant import u
        while not event.wait(.1):
            if u.GetAsyncKeyState(0x1B)&0x8000:
                record('manual_escape_stop',folder=flow.folder,identity=flow.identity);event.set()
    threading.Thread(target=cancellation,daemon=True).start()
    try:
        if args.diagnose_audio:
            from rating_reader import question_marker
            image,lines,players=flow.top();flow.identity=question_marker(lines)
            if not {'prompt','run'}<=dict(flow.identity).keys():raise RuntimeError('诊断缺少完整题号')
            flow.bind_identity_pixels(image,lines);flow.v2_probe_on_silence=True;flow.v2_probe_on_start=True
            (flow.folder/'identity.json').write_text(json.dumps(list(flow.identity)),encoding='utf-8')
            record('audio_route_diagnostic_started',folder=flow.folder,identity=flow.identity,player='B')
            flow.record('B');result=False
        else:result=flow.run()
        print(json.dumps({'finished':True,'advanced':result,'folder':str(flow.folder)}),flush=True)
        return 0 if result else 1
    except BaseException as exc:
        exception('live_run_stopped',exc,folder=flow.folder,identity=flow.identity)
        print(json.dumps({'finished':False,'error':str(exc),'folder':str(flow.folder)},ensure_ascii=False),flush=True)
        return 1
    finally:
        event.set();flow.stop_capture()
        proc=getattr(flow,'analysis_process',None)
        if proc is not None and proc.poll() is None:stop_owned_tree(proc)
        from isolated_ocr import shared_ocr
        shared_ocr().close()
        capture=getattr(flow,'v2_capture',None)
        if capture is not None:capture.close()

if __name__=='__main__':
    try:code=main()
    except Exception as exc:
        from v2_handbook import exception
        exception('live_bootstrap_failed',exc,stage='before_flow_creation')
        raise
    raise SystemExit(code)
