import json,unittest,wave
from pathlib import Path
import numpy as np
import tests.test_conversation_archive_integration as archive_tests
from tests.test_conversation_archive_integration import ID,pcm
from conversation_capture_alignment import ContentAlignedBackend,RawCapture,align_capture
from conversation_partial_capture import Segment

class CaptureAlignmentTests(unittest.TestCase):
 def setUp(self):
  archive_tests.ArchiveIntegrationTests.setUp(self);self.counter=0
  self.roots={name:self.backend.seed_segments(ID,name,s['total']) for name,s in self.sources.items()}
 def tearDown(self):archive_tests.ArchiveIntegrationTests.tearDown(self)
 def raw(self,identity,player,total,start,end):
  source=self.sources[player]
  with wave.open(str(source['path']),'rb') as stream:
   rate=stream.getframerate();channels=stream.getnchannels();width=stream.getsampwidth()
   a=max(0,round((start-.1)*rate));b=min(stream.getnframes(),round((end+.2)*rate));stream.setpos(a)
   audio=stream.readframes(b-a)
  prefix=round(.3*rate);self.counter+=1;path=self.folder/('raw_'+str(self.counter)+'.wav')
  with wave.open(str(path),'wb') as stream:
   stream.setnchannels(channels);stream.setsampwidth(width);stream.setframerate(rate)
   stream.writeframes(bytes(prefix*channels*width)+audio)
  # Deliberately imprecise clock estimate: content, not this value, must align it.
  return RawCapture(path,identity,player,total,start-.2,.75)
 def test_original_recording_route_with_preroll_and_wrong_coarse_clock(self):
  self.backend=ContentAlignedBackend(self.roots,self.raw,self.folder/'aligned',
      {name:s['total'] for name,s in self.sources.items()},mapping_kind='archive_file_clock')
  flow=archive_tests.ArchiveIntegrationTests.flow(self)
  flow.record('A');flow.record('B')
  for name in ('A','B'):self.assertEqual(pcm(self.folder/(name+'.wav')),pcm(self.sources[name]['path']))
  reports=list((self.folder/'aligned').glob('*.alignment.json'));self.assertEqual(len(reports),2)
  self.assertFalse(any(json.loads(p.read_text())['live_page_clock_calibrated'] for p in reports))
  flow.mouse.click_box.assert_not_called()
 def test_wrong_raw_identity_is_rejected(self):
  raw=self.raw((('prompt','wrong'),('run','offline_replay')),'A',self.sources['A']['total'],6,17)
  with self.assertRaisesRegex(ValueError,'identity'):
   align_capture(raw,self.roots['A'],identity=ID,player='A',total=self.sources['A']['total'],start=6,end=17,output=self.folder/'bad.wav')
 def test_long_gap_is_chunked_and_new_verified_overlap_is_reused(self):
  self.sources['A']['retained_ranges']=[(0,4),(26,self.sources['A']['total'])]
  self.roots['A']=self.backend.seed_segments(ID,'A',self.sources['A']['total'])
  original_count=len(self.roots['A'])
  self.backend=ContentAlignedBackend(self.roots,self.raw,self.folder/'aligned',
      {'A':self.sources['A']['total']},mapping_kind='archive_file_clock')
  flow=archive_tests.ArchiveIntegrationTests.flow(self);flow.record('A')
  self.assertEqual(pcm(self.folder/'A.wav'),pcm(self.sources['A']['path']))
  self.assertEqual(self.counter,2);self.assertEqual(len(self.roots['A']),original_count)
  self.assertEqual(len(self.backend.seeds['A']),original_count+2)
 def test_coarse_clock_without_matching_content_cannot_verify(self):
  raw=self.raw(ID,'A',self.sources['A']['total'],6,17)
  with wave.open(str(raw.path),'rb') as stream:params=stream.getparams();n=stream.getnframes()
  rng=np.random.default_rng(66)
  with wave.open(str(raw.path),'wb') as stream:
   stream.setparams(params);stream.writeframes(rng.integers(-10000,10000,n*params.nchannels,dtype=np.int16).tobytes())
  with self.assertRaisesRegex(ValueError,'No unique PCM'):
   align_capture(raw,self.roots['A'],identity=ID,player='A',total=self.sources['A']['total'],start=6,end=17,output=self.folder/'bad.wav')
 def test_long_missing_opening_is_repaired_backwards_from_retained_tail(self):
  self.sources['A']['retained_ranges']=[(23,self.sources['A']['total'])]
  self.roots['A']=self.backend.seed_segments(ID,'A',self.sources['A']['total'])
  self.backend=ContentAlignedBackend(self.roots,self.raw,self.folder/'aligned',
      {'A':self.sources['A']['total']},mapping_kind='archive_file_clock')
  flow=archive_tests.ArchiveIntegrationTests.flow(self);flow.record('A')
  self.assertEqual(pcm(self.folder/'A.wav'),pcm(self.sources['A']['path']));self.assertEqual(self.counter,2)
 def test_no_matching_anchor_does_not_create_output(self):
  raw=self.raw(ID,'A',self.sources['A']['total'],6,17)
  with self.assertRaises(ValueError):
   align_capture(raw,[],identity=ID,player='A',total=self.sources['A']['total'],start=6,end=17,output=self.folder/'bad.wav')
  self.assertFalse((self.folder/'bad.wav').exists())
 def test_periodic_waveform_cannot_establish_unique_offset(self):
  rate=1000;signal=(10000*np.sin(np.arange(10000)*2*np.pi/20)).astype(np.int16)
  def save(path,data):
   with wave.open(str(path),'wb') as stream:
    stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(rate);stream.writeframes(data.tobytes())
  seedpath=self.folder/'periodic_seed.wav';rawpath=self.folder/'periodic_raw.wav'
  save(seedpath,signal[:4000]);save(rawpath,signal[2000:8000])
  seed=Segment(seedpath,ID,'A',10,0,True);raw=RawCapture(rawpath,ID,'A',10,2,1)
  with self.assertRaisesRegex(ValueError,'No unique PCM'):
   align_capture(raw,[seed],identity=ID,player='A',total=10,start=2,end=6,output=self.folder/'bad.wav')
if __name__=='__main__':unittest.main()

