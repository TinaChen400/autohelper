import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
import cv2
from conversation_auto import ConversationAuto
from conversation_listening import timeline_box

FIX=Path(__file__).parent/'fixtures/nov27_waveform_reset'

class WaveformResetIncidentTests(unittest.TestCase):
    def frames(self):
        image=cv2.imread(str(FIX/'page.png'))
        p=json.loads((FIX/'observation.json').read_text())['players']['B']
        p={**p,'timer':(4,70),'control':'resume'}
        box=timeline_box(image,p);self.assertIsNotNone(box)
        # Explicit transient-frame fault injection, not an archived failure
        # image: remove only the real detected strip from a copy in memory.
        missing=image.copy();x,y,w,h=box;missing[y-2:y+h+2,x-2:x+w+2]=255
        self.assertIsNone(timeline_box(missing,p))
        return image,missing,p

    def flow(self):
        f=ConversationAuto.__new__(ConversationAuto)
        f.mouse=Mock();f.note_player_action=Mock();f.status=Mock()
        def click(box,shape,before_press=None):
            if before_press:before_press()
        f.mouse.click_box.side_effect=click
        return f

    def test_transient_frame_is_refreshed_before_seeking_real_waveform(self):
        image,missing,p=self.frames();f=self.flow()
        zero={**p,'timer':(0,70)}
        f.read_player=Mock(side_effect=[(image,p),(image,p),(image,zero),(image,zero)])
        f.find=Mock(side_effect=AssertionError('No whole-page search'))
        f.wait_end=Mock(side_effect=AssertionError('Fresh waveform exists'))
        _,result=f.reset_for_recording(missing,p)
        self.assertEqual(result['timer'],(0,70))
        f.mouse.click_box.assert_called_once()
        f.find.assert_not_called()

    def test_persistent_missing_strip_finishes_old_audio_without_guessed_seek(self):
        image,missing,p=self.frames();f=self.flow()
        ended={**p,'timer':(70,70),'control':'play b'}
        f.read_player=Mock(return_value=(missing,p))
        f.find=Mock(return_value=(image,ended));f.wait_end=Mock()
        f.click_player=Mock(side_effect=lambda image,player,before_press:before_press())
        before=hashlib.sha256((FIX/'A.wav').read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            f.folder=Path(temp)
            _,result=f.reset_for_recording(missing,p)
            self.assertTrue((f.folder/'waveform_reset_unreadable_B.png').exists())
        self.assertEqual(result['timer'],(70,70))
        f.mouse.click_box.assert_not_called() # No seek target was guessed.
        f.click_player.assert_called_once() # Resume the known paused player.
        f.wait_end.assert_called_once()
        self.assertEqual(hashlib.sha256((FIX/'A.wav').read_bytes()).hexdigest(),before)

if __name__=='__main__':unittest.main()
