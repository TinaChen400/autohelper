import tempfile,threading,unittest,wave
from pathlib import Path
from unittest.mock import Mock
from conversation_recovery_adapter import ReplayCaptureProducer,RecorderProcess
ID=(('prompt','saved'),('run','test'))
class FakeRecorder:
 def __init__(self,folder,event):self.folder=folder;self.stopped=False
 def start(self):
  self.folder.mkdir(parents=True)
  with wave.open(str(self.folder/'whole.wav'),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(100);f.writeframes(bytes(200))
 def status(self):return {'audio_zero_monotonic':0}
 def stop(self):self.stopped=True
class FakeDriver:
 def __init__(self,flow,actions,clock):self.pending=True;self.active=None;self.completed=[];self.action=actions[0];self.n=0
 def tick(self):
  self.n+=1
  self.active={'phase':'playing','readings':[{'at':10,'current':6,'total':20}]}
  if self.n==3:self.pending=False;self.active=None;self.completed=[{'verified_end':self.action.end}]
class RecoveryAdapterTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.folder=Path(self.tmp.name)
  self.flow=Mock();self.flow.identity=ID;self.flow.event=threading.Event()
  self.recorders=[]
  def recorder(folder,event):
   result=FakeRecorder(folder,event);self.recorders.append(result);return result
  self.recorder=recorder
 def producer(self,driver=FakeDriver):return ReplayCaptureProducer(self.flow,self.folder,recorder_factory=self.recorder,driver_factory=driver,clock=lambda:10)
 def test_producer_requires_verified_replay_end_and_preserves_raw(self):
  raw=self.producer()(ID,'A',20,4,8)
  self.assertEqual(raw.estimated_origin,-4);self.assertTrue(raw.path.exists());self.assertTrue(self.recorders[0].stopped)
  self.assertEqual(self.flow.verify_replay_identity.call_count,2)
 def test_cancel_before_capture_has_no_recorder_or_driver_effect(self):
  self.flow.event.set()
  with self.assertRaisesRegex(RuntimeError,'cancelled'):self.producer()(ID,'A',20,4,8)
  self.assertEqual(self.recorders,[])
 def test_context_change_rejected_before_recorder(self):
  with self.assertRaises(ValueError):self.producer()((('prompt','other'),),'A',20,4,8)
  self.assertEqual(self.recorders,[])
 def test_driver_failure_stops_only_owned_recorder_and_preserves_evidence(self):
  class Broken(FakeDriver):
   def tick(self):raise RuntimeError('seek not verified')
  with self.assertRaisesRegex(RuntimeError,'seek not verified'):self.producer(Broken)(ID,'A',20,4,8)
  self.assertTrue(self.recorders[0].stopped);self.assertTrue((self.recorders[0].folder/'whole.wav').exists())
 def test_unverified_end_is_not_returned_as_capture(self):
  class Short(FakeDriver):
   def tick(self):self.pending=False;self.completed=[{'verified_end':3}]
  with self.assertRaisesRegex(RuntimeError,'end not verified'):self.producer(Short)(ID,'A',20,4,8)
  self.assertTrue(self.recorders[0].stopped)
 def test_changed_duration_is_rejected_before_alignment(self):
  class Changed(FakeDriver):
   def tick(self):
    super().tick();self.active['readings'][-1]['total']=21
  with self.assertRaisesRegex(RuntimeError,'duration changed'):self.producer(Changed)(ID,'A',20,4,8)
  self.assertTrue(self.recorders[0].stopped)
 def test_process_adapter_does_nothing_until_explicit_start(self):
  recorder=RecorderProcess(self.folder/'never',threading.Event())
  recorder.stop();self.assertFalse(recorder.folder.exists());self.assertIsNone(recorder.process)
if __name__=='__main__':unittest.main()
