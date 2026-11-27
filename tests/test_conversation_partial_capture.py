import hashlib,json,tempfile,unittest,wave
from pathlib import Path
from unittest.mock import patch
import numpy as np
from conversation_partial_capture import Segment,materialize,repair
ID=(('prompt','13471385'),('run','27117'))

class PartialCaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.rate=1000;self.total=10;self.number=0
        rng=np.random.default_rng(42)
        self.audio=rng.integers(-12000,12000,(10000,2),dtype=np.int16)
    def tearDown(self):self.temp.cleanup()
    def segment(self,start,end,**changes):
        self.number+=1;path=self.root/(str(self.number)+'.wav')
        pcm=changes.pop('pcm',self.audio[round(start*self.rate):round(end*self.rate)])
        rate=changes.pop('rate',self.rate)
        with wave.open(str(path),'wb') as stream:
            stream.setnchannels(2);stream.setsampwidth(2);stream.setframerate(rate);stream.writeframes(pcm.tobytes())
        values=dict(path=path,identity=ID,player='A',total=10,start=start,mapping_verified=True);values.update(changes)
        return Segment(**values)
    def runrepair(self,segments,callback=None,**options):
        calls=[]
        def capture(start,end):
            calls.append((start,end));return callback(start,end) if callback else self.segment(start,end)
        manifest=repair(segments,capture,identity=ID,player='A',total=10,output=self.root/'assembled.wav',**options)
        return json.loads(manifest.read_text()),calls
    def output(self):
        with wave.open(str(self.root/'assembled.wav'),'rb') as stream:
            return np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').reshape(-1,2)
    def test_front_middle_tail_exact_and_no_duplicate_samples(self):
        for spans in ([(3,10)],[(0,3),(7,10)],[(0,6)]):
            with self.subTest(spans=spans):
                originals=[self.segment(a,b) for a,b in spans]
                before={s.path:hashlib.sha256(s.path.read_bytes()).hexdigest() for s in originals}
                manifest,calls=self.runrepair(originals)
                self.assertEqual(manifest['state'],'complete');self.assertEqual(len(calls),1)
                np.testing.assert_array_equal(self.output(),self.audio)
                for p,digest in before.items():self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),digest)
                (self.root/'assembled.wav').unlink();(self.root/'assembled.repair.json').unlink()
    def test_two_gaps_only_capture_two_regions(self):
        manifest,calls=self.runrepair([self.segment(0,2),self.segment(4,6),self.segment(8,10)],overlap=.5)
        self.assertEqual(calls,[(1.5,4.5),(5.5,8.5)]);self.assertTrue(manifest['ready_for_inference'])
        np.testing.assert_array_equal(self.output(),self.audio)
    def test_complete_original_makes_zero_requests(self):
        manifest,calls=self.runrepair([self.segment(0,10)])
        self.assertEqual(calls,[]);self.assertEqual(manifest['state'],'complete')
    def test_shifted_audio_rejected_and_budget_consumed(self):
        def shifted(a,b):
            data=np.roll(self.audio[round(a*1000):round(b*1000)],10,axis=0)
            return self.segment(a,b,pcm=data)
        manifest,calls=self.runrepair([self.segment(0,6)],shifted,max_attempts=2)
        self.assertEqual(manifest['state'],'exhausted');self.assertEqual(len(calls),2)
        self.assertFalse((self.root/'assembled.wav').exists())
    def test_wrong_identity_rejected_then_retry_succeeds(self):
        count=[0]
        def capture(a,b):
            count[0]+=1
            return self.segment(a,b,identity=(('prompt','99999'),('run','27117'))) if count[0]==1 else self.segment(a,b)
        manifest,calls=self.runrepair([self.segment(0,6)],capture)
        self.assertEqual([x['state'] for x in manifest['attempts']],['rejected','accepted'])
    def test_no_implicit_resampling(self):
        manifest,_=self.runrepair([self.segment(0,6)],lambda a,b:self.segment(a,b,rate=2000),max_attempts=1)
        self.assertEqual(manifest['state'],'exhausted')
    def test_silent_overlap_cannot_establish_alignment(self):
        self.audio[:]=0;self.audio[7000:]=1234
        manifest,_=self.runrepair([self.segment(0,6)],max_attempts=1)
        self.assertEqual(manifest['state'],'exhausted')
    def test_unheard_region_not_requested(self):
        manifest,calls=self.runrepair([self.segment(0,6)],heard_until=7)
        self.assertEqual(calls,[]);self.assertEqual(manifest['state'],'blocked_unheard')
    def test_failed_adapter_preserves_original_and_exhausts(self):
        original=self.segment(0,6);before=original.path.read_bytes()
        def fail(a,b):raise RuntimeError('simulated recording interrupted')
        manifest,calls=self.runrepair([original],fail,max_attempts=2)
        self.assertEqual(len(calls),2);self.assertEqual(original.path.read_bytes(),before)
        self.assertEqual(manifest['state'],'exhausted')
    def test_mapping_flag_cannot_be_omitted(self):
        with self.assertRaises(ValueError):self.runrepair([self.segment(0,6,mapping_verified=False)])
    def test_existing_output_never_overwritten(self):
        output=self.root/'assembled.wav';output.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):self.runrepair([self.segment(0,6)])
        self.assertEqual(output.read_bytes(),b'keep')
    def test_output_io_failure_is_recorded_without_approving_audio(self):
        original=self.segment(0,10);before=original.path.read_bytes()
        output=self.root/'assembled.wav';normal_open=Path.open
        def fail_write(path,mode='r',*args,**kwargs):
            if path==output and mode=='xb':raise OSError('simulated full disk')
            return normal_open(path,mode,*args,**kwargs)
        with patch.object(Path,'open',fail_write):
            with self.assertRaises(OSError):self.runrepair([original])
        manifest=json.loads((self.root/'assembled.repair.json').read_text())
        self.assertEqual(manifest['state'],'output_failed')
        self.assertFalse(manifest['ready_for_inference'])
        self.assertEqual(original.path.read_bytes(),before)
    def test_corrupted_short_pcm_rejected(self):
        segment=self.segment(0,6);data=segment.path.read_bytes();segment.path.write_bytes(data[:-4])
        with self.assertRaises(ValueError):self.runrepair([segment])
    def test_short_overlap_rejected(self):
        manifest,_=self.runrepair([self.segment(0,6)],lambda a,b:self.segment(5.9,b),max_attempts=1)
        self.assertEqual(manifest['state'],'exhausted')
    def test_exact_gap_without_overlap_is_rejected(self):
        manifest,_=self.runrepair([self.segment(0,6)],lambda a,b:self.segment(6,b),max_attempts=1)
        self.assertEqual(manifest['state'],'exhausted')
    def test_source_mutated_during_adapter_call_is_not_silently_reused(self):
        original=self.segment(0,6)
        def capture(a,b):
            altered=self.audio[:6000].copy()
            altered[:1000]=0
            with wave.open(str(original.path),'wb') as stream:
                stream.setnchannels(2);stream.setsampwidth(2);stream.setframerate(1000)
                stream.writeframes(altered.tobytes())
            return self.segment(a,b)
        manifest,_=self.runrepair([original],capture,max_attempts=1)
        self.assertEqual(manifest['state'],'exhausted')
        self.assertIn('Original evidence changed',manifest['attempts'][0]['error'])
        self.assertFalse((self.root/'assembled.wav').exists())
    def test_dc_jump_in_overlap_is_rejected(self):
        def changed(a,b):
            pcm=self.audio[round(a*1000):round(b*1000)].astype(np.int32)+4000
            return self.segment(a,b,pcm=pcm.astype(np.int16))
        manifest,_=self.runrepair([self.segment(0,6)],changed,max_attempts=1)
        self.assertEqual(manifest['state'],'exhausted')
    def test_quiet_channel_mismatch_cannot_hide_behind_loud_channel(self):
        self.audio[:,1]=(self.audio[:,1]/100).astype(np.int16)
        def shifted(a,b):
            data=self.audio[round(a*1000):round(b*1000)].copy()
            data[:,1]=np.roll(data[:,1],10)
            return self.segment(a,b,pcm=data)
        manifest,_=self.runrepair([self.segment(0,6)],shifted,max_attempts=1)
        self.assertEqual(manifest['state'],'exhausted')
    def test_channel_dropout_is_rejected(self):
        def muted(a,b):
            data=self.audio[round(a*1000):round(b*1000)].copy();data[:,1]=0
            return self.segment(a,b,pcm=data)
        manifest,_=self.runrepair([self.segment(0,6)],muted,max_attempts=1)
        self.assertEqual(manifest['state'],'exhausted')
    def test_mono_partial_capture_remains_supported(self):
        def mono(a,b):
            segment=self.segment(a,b)
            with wave.open(str(segment.path),'wb') as stream:
                stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(1000)
                stream.writeframes(self.audio[round(a*1000):round(b*1000),0].tobytes())
            return segment
        manifest,_=self.runrepair([mono(0,6)],mono)
        self.assertEqual(manifest['state'],'complete')
        with wave.open(str(self.root/'assembled.wav'),'rb') as stream:
            self.assertEqual(stream.getnchannels(),1)
            np.testing.assert_array_equal(np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2'),self.audio[:,0])
    def test_third_round_randomized_sample_rates_and_gap_locations(self):
        for rate in (8000,16000,48000):
            for seed in range(5):
                with self.subTest(rate=rate,seed=seed),tempfile.TemporaryDirectory() as temporary:
                    self.root=Path(temporary);self.rate=rate
                    rng=np.random.default_rng(seed)
                    self.audio=rng.integers(-12000,12000,(rate*10,2),dtype=np.int16)
                    left=float(rng.uniform(2,4));right=float(rng.uniform(6,8))
                    left=round(left*rate)/rate;right=round(right*rate)/rate
                    manifest,calls=self.runrepair([self.segment(0,left),self.segment(right,10)],overlap=.5)
                    self.assertEqual(manifest['state'],'complete')
                    self.assertEqual(len(calls),1)
                    self.assertNotEqual(calls[0],(0.,10.))
                    np.testing.assert_array_equal(self.output(),self.audio)
    def test_tiny_original_never_triggers_full_rerecord(self):
        manifest,calls=self.runrepair([self.segment(0,.1)])
        self.assertEqual(manifest['state'],'blocked_insufficient_overlap')
        self.assertEqual(calls,[])
if __name__=='__main__':unittest.main()
