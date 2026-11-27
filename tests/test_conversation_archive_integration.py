import hashlib,json,tempfile,threading,unittest,wave
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from conversation_archive_capture import ArchiveCaptureBackend
from conversation_auto import ConversationAuto

ID=(('prompt','archive_fixture'),('run','offline_replay'))
ROOT=Path(__file__).resolve().parents[1]
def pcm(path):
 with wave.open(str(path),'rb') as stream:return stream.readframes(stream.getnframes())
class ArchiveIntegrationTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
  self.sources={}
  for name in ('A','B'):
   path=ROOT/'artifacts/conversation_offline_full'/(name+'.wav')
   with wave.open(str(path),'rb') as stream:total=stream.getnframes()/stream.getframerate()
   self.sources[name]={'path':path,'identity':ID,'total':total,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
       'retained_ranges':[(0,8),(15,total)]}
  self.backend=ArchiveCaptureBackend(self.sources,self.folder/'segments')
 def tearDown(self):self.temp.cleanup()
 def flow(self,offline=True):
  flow=ConversationAuto.__new__(ConversationAuto);flow.identity=ID;flow.folder=self.folder
  flow.recovery_backend=self.backend;flow.offline_replay=offline;flow.status=Mock();flow.mouse=Mock();flow.durations={}
  flow.event=threading.Event()
  def find(name):
   return np.zeros((100,200,3),dtype=np.uint8),{'name':name,'timer':(0,self.sources[name]['total']),'control':'play '+name.lower()}
  flow.find=Mock(side_effect=find);return flow
 def test_original_audio_uses_record_route_and_only_missing_interval(self):
  before={n:s['sha256'] for n,s in self.sources.items()};flow=self.flow()
  flow.record('A');flow.record('B')
  self.assertEqual(len(self.backend.calls),2)
  for call in self.backend.calls:self.assertEqual((call['start'],call['end']),(6.,17.))
  for name in ('A','B'):
   self.assertEqual(pcm(self.folder/(name+'.wav')),pcm(self.sources[name]['path']))
   sidecar=json.loads((self.folder/(name+'_playback.json')).read_text())
   self.assertTrue(sidecar['complete_recording_file_verified']);self.assertFalse(sidecar['complete_playback_observed'])
   self.assertEqual(hashlib.sha256(self.sources[name]['path'].read_bytes()).hexdigest(),before[name])
  flow.mouse.click_box.assert_not_called();flow.mouse.scroll.assert_not_called()
 def test_archive_file_clock_cannot_be_used_as_live_player_clock(self):
  with self.assertRaisesRegex(RuntimeError,'时间映射'):self.flow(offline=False).record('A')
  self.assertEqual(self.backend.calls,[])
 def test_backend_factory_binds_once_to_the_current_flow(self):
  flow=self.flow();factory=Mock(side_effect=lambda current:self.backend)
  # A plain callable factory deliberately has no backend methods.
  def bind(current):return factory(current)
  flow.recovery_backend=bind;flow.record('A');flow.record('B')
  factory.assert_called_once_with(flow);self.assertIs(flow.recovery_backend,self.backend)
 def test_wrong_question_or_changed_file_hash_is_rejected(self):
  self.sources['A']['identity']=(('prompt','wrong'),('run','offline_replay'))
  with self.assertRaises(ValueError):self.flow().record('A')
  self.sources['A']['identity']=ID;self.sources['A']['sha256']='not_the_original_hash'
  with self.assertRaises(ValueError):self.flow().record('A')
 def test_page_duration_cannot_replace_file_duration(self):
  with self.assertRaisesRegex(ValueError,'duration mismatch'):self.backend.seed_segments(ID,'A',27)
 def test_no_backend_keeps_existing_capture_route_available(self):
  flow=self.flow();flow.recovery_backend=None
  self.assertFalse(flow.try_partial_record('A',self.sources['A']['total']))
 def test_empty_retained_audio_never_falls_back_to_full_rerecord(self):
  self.sources['A']['retained_ranges']=[];flow=self.flow()
  with self.assertRaisesRegex(RuntimeError,'未自动整段重录'):flow.record('A')
  self.assertEqual(self.backend.calls,[]);flow.mouse.click_box.assert_not_called()
 def test_preflight_failure_does_not_consume_capture_attempt(self):
  self.backend.preflight_capture=Mock(side_effect=RuntimeError('context changed'))
  flow=self.flow()
  with self.assertRaisesRegex(RuntimeError,'blocked_preflight'):flow.record('A')
  manifest=json.loads((self.folder/'A.repair.json').read_text())
  self.assertEqual(manifest['attempts'],[]);self.assertEqual(self.backend.calls,[])
 def test_no_hidden_full_rerecord_when_repair_fails(self):
  flow=self.flow();self.backend.capture_verified=Mock(side_effect=RuntimeError('interrupted adapter'))
  with self.assertRaisesRegex(RuntimeError,'exhausted'):flow.record('A')
  self.assertEqual(self.backend.capture_verified.call_count,5)
  self.assertFalse((self.folder/'A.wav').exists());flow.mouse.click_box.assert_not_called()
if __name__=='__main__':unittest.main()
