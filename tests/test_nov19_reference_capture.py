"""Saved native reference frames and bounded capture recovery; no native input."""
import json,unittest
from pathlib import Path
from unittest.mock import Mock
import cv2,numpy as np
from conversation_reference import reference_rows,load_reference,capture_reference
from conversation_auto import NativeReferenceReadUnavailable
from conversation_pointer import nearby_clear_point

class Nov19ReferenceCaptureTests(unittest.TestCase):
    def test_real_frames_keep_both_native_reference_controls(self):
        fixtures=Path(__file__).parent/'fixtures'
        samples=json.loads((fixtures/'nov19_native_reference_rows.json').read_text(encoding='utf-8-sig'))
        for sample,name,current in zip(samples,('playing','terminal'),(20,21)):
            with self.subTest(frame=name):
                image=cv2.imread(str(fixtures/f'nov19_native_reference_{name}.png'))
                lines=[(np.asarray(row['box']),row['text'],row['score']) for row in sample['lines']]
                rows=reference_rows(lines,image)
                self.assertEqual(set(rows),{'Reference1','Reference2'})
                self.assertEqual(rows['Reference1']['timer'],(current,21))
                self.assertEqual(rows['Reference2']['timer'],(0,0))
                self.assertEqual(rows['Reference1']['control'],'pause' if name=='playing' else 'play reference1')
                for player in rows.values():
                    x,y=nearby_clear_point(image,player)
                    bx,by,bw,bh=player['button']
                    self.assertFalse(x-3<bx+bw+6 and x+48>bx-6
                                     and y-3<by+bh+6 and y+48>by-6)

    def test_unreadable_lazy_load_keeps_partial_and_returns_for_clean_replay(self):
        flow=Mock();flow.capture_native_first_pass=True
        initial={'name':'Reference1','timer':(0,0),'control':'play reference1'}
        partial={**initial,'timer':(12,21),'control':'pause'}
        flow.read_player.side_effect=NativeReferenceReadUnavailable('native icon unreadable')
        flow.find.return_value=(None,partial)
        image,player,complete=load_reference(flow,'Reference1',None,initial)
        self.assertFalse(complete)
        self.assertEqual(player,partial)
        flow.start_capture.assert_called_once_with('Reference1',revision='load')
        flow.stop_capture.assert_called_once()
        flow.finish_capture.assert_not_called()

    def test_unreadable_lazy_load_is_not_partial_audio_completion(self):
        flow=Mock();flow.capture_native_first_pass=True
        initial={'name':'Reference1','timer':(0,0),'control':'play reference1'}
        partial={**initial,'timer':(12,21),'control':'pause'}
        flow.find.side_effect=[(None,initial),(None,partial)]
        flow.read_player.side_effect=NativeReferenceReadUnavailable('native icon unreadable')
        capture_reference(flow,'Reference1')
        flow.wait_end.assert_called_once_with(partial)
        flow.record.assert_called_once_with('Reference1')
        flow.finish_capture.assert_not_called()

    def test_unloaded_duration_cannot_be_promoted_after_read_failure(self):
        flow=Mock();flow.capture_native_first_pass=True
        initial={'name':'Reference1','timer':(0,0),'control':'play reference1'}
        flow.find.return_value=(None,initial)
        flow.read_player.side_effect=NativeReferenceReadUnavailable('native icon unreadable')
        with self.assertRaises(NativeReferenceReadUnavailable):
            load_reference(flow,'Reference1',None,initial)
        flow.finish_capture.assert_not_called()
