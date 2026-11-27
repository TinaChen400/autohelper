"""Real saved-pixel OCR + virtual controls/device; never touches a live window."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock
import cv2
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from conversation_auto import ConversationAuto,read_start_identity
from conversation_fast_start import reference_start_view,warm_ocr
from conversation_reference import pause_dialogues_for_reference,capture_reference
from vision import Detector


class FirstClick(Exception):pass


def main():
    evidence=ROOT/'tests/fixtures/nov27_reference_speed'
    header=cv2.imread(str(evidence/'header.png'))
    handover=cv2.imread(str(evidence/'handover.png'))
    output=ROOT/'artifacts/reference_startup_speed_check';output.mkdir(exist_ok=True)
    detector=Detector()
    live=ROOT/'tests/fixtures/nov27_live_fast_repair'
    live_header=cv2.imread(str(live/'header.png'));live_handover=cv2.imread(str(live/'partial_top.png'))
    live_bottom=cv2.imread(str(live/'bottom.png'))
    start=json.loads((live/'start_clicked.json').read_text())['start_clicked_at'].replace('Z','+00:00')
    first_event=json.loads((live/'events.jsonl').read_text(encoding='utf-8').splitlines()[0])['at']
    preflight=(datetime.fromisoformat(first_event)-datetime.fromisoformat(start)).total_seconds()
    report={'scope':'saved-pixel production-code replay; virtual mouse and audio device',
        'online_verified':False,'desktop_input_sent':False,'fresh_model_inference':False,
        'virtual_recorder_startup_seconds':2.0,'virtual_wheel_notch_seconds':.1,
        'saved_service_and_guard_pre_identify_seconds':round(preflight,3)}
    cases=('unprepared_baseline','prewarmed_header','prewarmed_bottom_start',
           'live_header','live_coalesced_top_scroll','live_changed_reference_pixels')
    for case in cases:
        preparation=0.
        is_live=case.startswith('live_')
        case_header=live_header if is_live else header
        case_handover=live_handover if is_live else handover
        if case!='unprepared_baseline':
            detector.ocr.close()  # Do not reuse the preceding screenshot's text cache.
            warm_started=time.monotonic();warm_ocr();preparation=time.monotonic()-warm_started
            detector=Detector()
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            flow=ConversationAuto.__new__(ConversationAuto)
            flow.folder=Path(tmp);flow.identity=();flow.detector=detector;flow.hwnd=1
            flow.capture=None;flow.durations={};flow.recovery_backend=None
            flow.last_player=None;flow.send=Mock();flow.persona_fast_path=True
            flow.budget=preflight
            flow.frame=live_bottom if case=='live_coalesced_top_scroll' else (
                case_handover if case=='prewarmed_bottom_start' else case_header)
            upward=0
            def scroll(image,down=True,notches=3):
                nonlocal upward
                flow.budget+=.5+notches*.1
                if not down:upward+=1
                flow.frame=case_handover if down or (case=='live_coalesced_top_scroll' and upward==1) else case_header
                if case=='live_changed_reference_pixels' and not down:
                    flow.frame=case_header.copy();flow.frame[636,715,0]^=1
            flow.scroll_page=scroll;flow.grab=lambda hwnd:(flow.frame,None)
            mouse=SimpleNamespace(interference_count=0,expected=(0,0),geometry=(0,0,header.shape[1],header.shape[0]),
                check=lambda:None,check_context=lambda **kwargs:None,check_observation=lambda:False)
            def wait(seconds):flow.budget+=seconds
            mouse.wait=mouse.wait_observation=wait
            def move(point,shape,**kwargs):mouse.expected=point;flow.budget+=.3
            mouse.move=move;mouse.position=lambda:mouse.expected
            def click(*args,**kwargs):
                before=kwargs.get('before_press')
                if before:before()
                flow.budget+=.4
                raise FirstClick()
            mouse.click_box=click;flow.mouse=mouse
            flow.start_capture=lambda *args,**kwargs:wait(2.)
            began=time.monotonic()
            stages={};checkpoint=began
            try:
                view=reference_start_view(flow)
                stages['header']=round(time.monotonic()-checkpoint,3);checkpoint=time.monotonic()
                if view is None:raise RuntimeError('Explicit reference header was not recognized')
                image,lines,players=view
                flow.identity,identity_lines=read_start_identity(detector,image,lines)
                if not is_live and dict(flow.identity)!={'prompt':'15897899','run':'31462'}:
                    raise RuntimeError('Replay badge identity did not match the registered live question: '+str(flow.identity))
                stages['identity']=round(time.monotonic()-checkpoint,3);checkpoint=time.monotonic()
                flow.bind_identity_pixels(image,identity_lines)
                # Bind the initial pixel cache to the independently read badge.
                for entry in flow.player_pixel_cache.values():entry['identity']=tuple(flow.identity)
                flow.reference_initial_view=view
                pause_dialogues_for_reference(flow)
                stages['dialogue_idle_check']=round(time.monotonic()-checkpoint,3);checkpoint=time.monotonic()
                flow.reference_capture_scope=(tuple(flow.identity),mouse.interference_count)
                capture_reference(flow,'Reference1')
                raise RuntimeError('Replay did not reach the reference Play click')
            except FirstClick:
                wall=time.monotonic()-began
                stages['prepare_and_click']=round(time.monotonic()-checkpoint,3)
                total=wall+flow.budget
                report[case]={'real_processing_seconds':round(wall,3),
                    'registered_rule_template_used':json.loads((flow.folder/'fast_start_observation.json').read_text())['registered_rule_pixels_reused'],
                    'resource_preparation_before_start_seconds':round(preparation,3),
                    'virtual_device_and_input_seconds':round(flow.budget,3),
                    'real_stage_seconds':stages,
                    'identity_read_from_current_pixels':flow.identity,
                    'fast_path_diagnostics':json.loads((flow.folder/'fast_start_diagnostics.json').read_text()),
                    'anchor_restore':json.loads((flow.folder/'reference_anchor_restore.json').read_text()),
                    'offline_combined_seconds_to_click':round(total,3),
                    'under_20_seconds_in_this_offline_replay':total<=20}
    files=('conversation_fast_start.py','conversation_auto.py','conversation_reference.py','integrated_app.py','vision.py',
           'assets/reference_persona_header_v1.png','assets/reference_persona_header_v1.json','scripts/check_reference_startup_speed.py')
    report['source_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    report['evidence_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for directory in (evidence,ROOT/'tests/fixtures/nov27_live_fast_repair') for p in directory.iterdir() if p.is_file()}
    report['passed']=all(report[n]['under_20_seconds_in_this_offline_replay'] for n in cases if n!='unprepared_baseline')
    report['unprepared_baseline_is_not_a_ready_app_start']=True
    report['service_and_guard_preflight_not_replayed']=True
    report['service_guard_note']='No live service/guardian launch; their observed pre-identify wait in the 84.619s receipt is included in each replay.'
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'passed':report['passed'],'cases':{n:{k:report[n][k] for k in ('offline_combined_seconds_to_click','real_stage_seconds','anchor_restore')} for n in cases},'report':str(output/'report.json')},indent=2))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
