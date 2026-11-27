"""Production recording control on archived WAVs and a virtual audio device."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock,patch
import wave
import numpy as np

from conversation_auto import ConversationAuto
from tests.conversation_replay_fake import VirtualPlayers

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'artifacts/conversation_auto/20261104_084844_443671/B.wav'


class ArchivedRecordFlow(ConversationAuto):
    def __init__(self,folder,seek_works):
        self.folder=Path(folder);self.backend=VirtualPlayers({'A':15,'B':17})
        self.backend.seek_works=seek_works
        self.mouse=self.backend.mouse
        self.mouse.wait_observation=self.mouse.wait
        self.mouse.observation_glide=lambda *args:None
        self.event=self.backend.event;self.send=Mock();self.status=Mock()
        self.identity=(('prompt','13589440'),('run','27242'))
        self.durations={};self.capture=None;self.current_capture_folder=None
        self.recovery_backend=None;self.offline_replay=True
        self.replay_revision=None;self.replay_interrupted=False
        self.started_captures=[];self.controls=[]

    def find(self,name):
        self.backend.advance(.2)
        return self.backend.picture(name)

    def read_player(self,anchor):
        self.backend.advance(.5)
        return self.backend.picture(anchor['name'])

    def click_player(self,image,player,before_press=None):
        if before_press:before_press()
        name=player['name'];state=self.backend.players[name]
        if state['playing']:state['playing']=False;action='pause'
        else:
            if state['position']>=self.backend.durations[name]:state['position']=0.
            state['playing']=True;action='play'
        self.controls.append((name,action))

    def start_capture(self,name,revision=0):
        folder=self.folder/('capture_'+name+('_retry_'+str(revision) if revision else ''))
        folder.mkdir();self.current_capture_folder=folder;self.started_captures.append(folder)
        path=folder/'whole.wav'
        if revision==0:
            with wave.open(str(SOURCE)) as source,wave.open(str(path),'wb') as output:
                output.setparams(source.getparams());output.writeframes(source.readframes(round(source.getframerate()*.1)))
            # Reproduce A->B autoplay while the recording device is starting.
            self.backend.players['B'].update(position=7.,playing=True)
        else:shutil.copy2(SOURCE,path)
        with wave.open(str(path)) as audio:
            pcm=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2')
            seconds=audio.getnframes()/audio.getframerate()
        status=folder/'capture_status.json'
        info={'state':'recording','pcm_peak':int(np.max(np.abs(pcm.astype(np.int32)))),'seconds':seconds,
              'offline_virtual_device':True,'archived_source':str(SOURCE)}
        status.write_text(json.dumps(info))
        class Capture:
            def wait(self,timeout=None):
                info['state']='saved';status.write_text(json.dumps(info));return 0
        self.capture=Capture()


class PointerAutoplayRecordFlow(ArchivedRecordFlow):
    """Recorded Nov24 race: idle at device start, late autoplay before press."""
    def __init__(self,folder):
        super().__init__(folder,True)
        self.race_injected=False

    def start_capture(self,name,revision=0):
        super().start_capture(name,revision)
        if not revision:
            # Unlike the device-startup fixture, this race happens later,
            # during pointer movement, after record()'s final idle check.
            self.backend.players[name].update(position=0.,playing=False)

    def click_player(self,image,player,before_press=None):
        if player['name']=='B' and not self.race_injected:
            self.race_injected=True
            self.backend.players['B'].update(position=5.,playing=True)
            self.backend.advance(.9)
        return super().click_player(image,player,before_press)


class RecordPipelineOfflineTests(unittest.TestCase):
    def test_pointer_autoplay_preserves_failed_audio_and_publishes_full_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            flow=PointerAutoplayRecordFlow(folder)
            # A has already finished; it must remain untouched by B recovery.
            a=Path(folder)/'A.wav';a.write_bytes(b'verified other recording')
            original_a=hashlib.sha256(a.read_bytes()).hexdigest()
            with patch('conversation_auto.time.monotonic',side_effect=lambda:flow.backend.now):
                flow.record('B')
            self.assertTrue(flow.race_injected)
            self.assertEqual(len(flow.started_captures),2)
            first,clean=flow.started_captures
            self.assertIn('origin_1',clean.name)
            self.assertTrue((first/'STOP').is_file())
            self.assertTrue((first/'whole.wav').is_file())
            self.assertEqual(hashlib.sha256((Path(folder)/'B.wav').read_bytes()).hexdigest(),hashlib.sha256(SOURCE.read_bytes()).hexdigest())
            self.assertEqual(hashlib.sha256(a.read_bytes()).hexdigest(),original_a)
            proof=json.loads((Path(folder)/'B_playback.json').read_text())
            self.assertTrue(proof['complete_playback_observed'])
            self.assertLessEqual(proof['readings'][0]['current'],3)
            self.assertEqual(proof['readings'][-1]['current'],17)
            self.assertTrue(all(n=='B' for n,action in flow.controls))
            self.assertIsNone(flow.capture)

    def test_startup_race_discards_partial_and_publishes_only_clean_full_copy(self):
        original=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        for seek_works in (True,False):
            with self.subTest(seek_works=seek_works),tempfile.TemporaryDirectory() as folder:
                flow=ArchivedRecordFlow(folder,seek_works)
                with patch('conversation_auto.time.monotonic',side_effect=lambda:flow.backend.now):
                    flow.record('B')
                self.assertEqual(len(flow.started_captures),2)
                first,clean=flow.started_captures
                with wave.open(str(first/'whole.wav')) as audio:
                    self.assertLess(audio.getnframes()/audio.getframerate(),1)
                self.assertTrue((first/'STOP').exists())
                self.assertEqual(hashlib.sha256((clean/'whole.wav').read_bytes()).hexdigest(),original)
                self.assertEqual(hashlib.sha256((Path(folder)/'B.wav').read_bytes()).hexdigest(),original)
                proof=json.loads((Path(folder)/'B_playback.json').read_text())
                self.assertTrue(proof['complete_playback_observed'])
                self.assertLessEqual(proof['readings'][0]['current'],3)
                self.assertEqual(proof['readings'][-1]['current'],17)
                self.assertIsNone(flow.capture)
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(),original)


if __name__=='__main__':unittest.main()
