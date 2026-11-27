"""Real saved-pixel OCR plus explicitly virtual unheard gate, no online input."""
import hashlib,json,sys,tempfile,time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from vision import Detector
from conversation_auto import ConversationAuto,read_start_identity,start_listening_button
from conversation_fast_start import reference_start_view

class FirstClick(Exception):pass

def main():
    output=ROOT/'artifacts/no_reference_start_speed';output.mkdir(exist_ok=True)
    source=ROOT/'tests/fixtures/nov27_start_gate_false_reject/page.png'
    began=time.monotonic();image=cv2.imread(str(source));detector=Detector()
    with tempfile.TemporaryDirectory(dir=output) as temp:
        f=ConversationAuto.__new__(ConversationAuto);f.folder=Path(temp);f.identity=()
        f.detector=detector;f.hwnd=1;f.grab=lambda h:(image,None);f.status=Mock()
        virtual_wait=2.0 # Explicit assumed service budget; not a measured launch.
        def wait(seconds):
            nonlocal virtual_wait
            virtual_wait+=seconds
        f.mouse=SimpleNamespace(check=lambda:None,wait=wait)
        f.scroll_page=Mock(side_effect=AssertionError('No form navigation before Play'))
        view=reference_start_view(f)
        if view is None:raise RuntimeError('Saved header was not recognized')
        frame,lines,players=view
        f.identity,_=read_start_identity(detector,frame,lines)
        # This incident contains a real visible gate and A at zero. No
        # synthetic button label, timer or control state is inserted.
        gate=start_listening_button(lines,players)
        if gate is None:raise RuntimeError('No gate in saved incident')
        f.observe=Mock(side_effect=AssertionError('No second page OCR before clicking'))
        def click(box,shape,before_press=None):
            nonlocal virtual_wait
            if before_press:before_press()
            if tuple(box)!=gate:raise AssertionError('Wrong virtual gate')
            virtual_wait+=.4
            raise FirstClick()
        f.mouse.click_box=click
        try:f.ensure_listening_started((frame,lines,players))
        except FirstClick:pass
        else:raise RuntimeError('Virtual Play was not reached')
        elapsed=time.monotonic()-began
        report={'scope':'real unplayed gate pixels and production prepress check; virtual mouse and service budget',
            'screenshot_contains_start_listening':True,'synthetic_gate_or_zero_state':False,'online_verified':False,'desktop_input_sent':False,
            'service_startup_measured':False,'assumed_service_seconds':2.,
            'real_processing_seconds':round(elapsed,3),'virtual_wait_and_input_seconds':virtual_wait,
            'offline_combined_seconds':round(elapsed+virtual_wait,3),
            'under_20_in_virtual_gate_replay':elapsed+virtual_wait<=20,
            'form_navigation_before_click':False,
            'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('conversation_auto.py','conversation_fast_start.py','conversation_task_profile.py')},
            'evidence_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
        (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
        return 0 if report['under_20_in_virtual_gate_replay'] else 1

if __name__=='__main__':raise SystemExit(main())
