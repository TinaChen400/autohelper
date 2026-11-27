"""Production partial-record producer; all effects are invoked only on capture().

Tests inject recorder/driver substitutes. Importing this module has no UI,
process, network, or audio-device effects.
"""
import json,subprocess,time
from pathlib import Path
from conversation_capture_alignment import RawCapture,ContentAlignedBackend
from conversation_listening import Replay

class RecorderProcess:
    def __init__(self,folder,event,root=None):
        self.folder=Path(folder);self.event=event;self.root=Path(root or Path(__file__).resolve().parent);self.process=None
    def status(self):
        return json.loads((self.folder/'capture_status.json').read_text(encoding='utf-8'))
    def start(self):
        self.folder.mkdir(parents=True,exist_ok=False)
        with (self.folder/'capture.log').open('w',encoding='utf-8') as log:
            self.process=subprocess.Popen([str(self.root/'audio_lab/.venv/Scripts/python.exe'),
                str(self.root/'audio_lab/live_capture.py'),'--folder',str(self.folder)],cwd=self.root,
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            if self.event.is_set():raise RuntimeError('Partial capture cancelled before readiness')
            if self.process.poll() is not None:raise RuntimeError('Partial recorder exited before readiness')
            try:
                info=self.status()
                if info.get('state')=='recording' and isinstance(info.get('audio_zero_monotonic'),(int,float)):return
            except (OSError,ValueError):pass
            self.event.wait(.05)
        raise RuntimeError('Partial recorder readiness timed out')
    def stop(self):
        if self.process is None:return
        (self.folder/'STOP').touch()
        try:self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.process.terminate();self.process.wait(timeout=5)
            raise RuntimeError('Partial recorder did not save cleanly; raw evidence retained')
        info=self.status()
        if info.get('state')!='saved' or not (self.folder/'whole.wav').is_file():
            raise RuntimeError('Partial recorder output not saved')

class ReplayCaptureProducer:
    def __init__(self,flow,folder,*,recorder_factory=RecorderProcess,driver_factory=None,clock=time.monotonic):
        self.flow=flow;self.folder=Path(folder);self.recorder_factory=recorder_factory
        self.driver_factory=driver_factory;self.clock=clock;self.sequence=0
    def preflight(self,identity,player,total,start,end):
        flow=self.flow
        if dict(flow.identity)!=dict(identity) or player not in ('A','B') or not 0<=start<end<=total<=300:
            raise ValueError('Partial capture context changed')
        if flow.event.is_set():raise RuntimeError('Partial capture already cancelled')
        flow.verify_replay_identity()
    def __call__(self,identity,player,total,start,end):
        self.preflight(identity,player,total,start,end)
        flow=self.flow
        self.sequence+=1;folder=self.folder/(player+'_attempt_'+str(self.sequence))
        recorder=self.recorder_factory(folder,flow.event)
        factory=self.driver_factory
        if factory is None:
            from conversation_replay import ReplayDriver
            factory=ReplayDriver
        action=Replay('partial_'+str(self.sequence),player,'partial_capture',start,end,'missing_recording_interval')
        driver=factory(flow,[action],self.clock)
        estimated=None;failure=None
        try:
            recorder.start()
            deadline=self.clock()+(end-start)+45
            while driver.pending:
                if flow.event.is_set():raise RuntimeError('Partial capture cancelled')
                if self.clock()>deadline:raise RuntimeError('Partial capture replay exceeded deadline')
                driver.tick()
                active=driver.active
                if active and active.get('phase')=='playing' and active.get('readings'):
                    reading=active['readings'][-1]
                    if reading['total']!=total:raise RuntimeError('Partial replay duration changed')
                    info=recorder.status();zero=info.get('audio_zero_monotonic')
                    if isinstance(zero,(int,float)):
                        estimated=reading['current']-(reading['at']-zero)
                flow.mouse.wait_observation(.05)
            if len(driver.completed)!=1 or driver.completed[0]['verified_end']<end:
                raise RuntimeError('Partial replay end not verified')
            if estimated is None:raise RuntimeError('Partial capture has no coarse clock observations')
            flow.verify_replay_identity()
            if dict(flow.identity)!=dict(identity):raise RuntimeError('Partial capture question changed')
        except Exception as exc:
            failure=exc
            raise
        finally:
            try:recorder.stop()
            except Exception as exc:
                if failure is None:raise
                # Keep the primary context/cancellation failure; retain cleanup evidence.
                if folder.exists():(folder/'cleanup_failure.json').write_text(json.dumps({'error':str(exc)}),encoding='utf-8')
        # This is only a bounded search estimate. ContentAlignedBackend must
        # establish a unique PCM match and verify both overlap boundaries.
        return RawCapture(folder/'whole.wav',tuple(identity),player,total,estimated,3.)

def verified_recovery_backend(flow,seeds,heard_limits):
    """Bind to a flow only when roots already have independently verified player clocks."""
    producer=ReplayCaptureProducer(flow,flow.folder/'partial_raw')
    return ContentAlignedBackend(seeds,producer,flow.folder/'partial_aligned',heard_limits,
                                 mapping_kind='player_clock_verified')
