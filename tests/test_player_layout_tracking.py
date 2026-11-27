import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2
import numpy as np
from player_pixel_cache import remember
from player_layout_tracking import relocate
from conversation_auto import ConversationAuto,PlayerRecognitionLimit


class LayoutTrackingTests(unittest.TestCase):
    def test_live_budget_exhaustion_rebinds_same_task_without_restarting_capture(self):
        root=Path(__file__).resolve().parents[1]/'artifacts'
        with tempfile.TemporaryDirectory(dir=root) as folder:
            f=ConversationAuto.__new__(ConversationAuto);f.folder=Path(folder)
            f.identity=(('prompt','16453970'),('run','30969'));f.player_layout_identity=f.identity
            f.auto_rebind_players=True;f.player_supplement_scans=2;f.capture=object()
            capture=f.capture;f.status=Mock();f.same_identity_pixels=Mock(return_value=True);f.bind_identity_pixels=Mock()
            p={'name':'A','header':(10,20,90,15),'button':(10,65,45,20),'timer':(18,18),'control':'play a'}
            f.observe=Mock(return_value=(np.zeros((120,300,3),np.uint8),[],{'A':p}))
            self.assertEqual(f.charge_player_supplement('A','transition'),p)
            self.assertIs(f.capture,capture);self.assertEqual(f.player_supplement_scans,0)
            self.assertTrue((f.folder/'player_layout_recovery.jsonl').exists())
            # A new, actually dispatched pause/seek starts a different state
            # transition and must not hit the previous transition's latch.
            f.note_player_action('A');f.player_supplement_scans=2
            self.assertEqual(f.charge_player_supplement('A','after_seek'),p)
            self.assertEqual(f.observe.call_count,2)
            f.player_supplement_scans=2
            with self.assertRaises(PlayerRecognitionLimit):f.charge_player_supplement('A','no_new_progress')
            self.assertEqual(f.observe.call_count,2)

    def test_exact_heading_tracks_vertical_scroll_and_rejects_duplicate_heading(self):
        im=np.full((500,600,3),255,np.uint8)
        cv2.putText(im,'Conversation A',(40,130),cv2.FONT_HERSHEY_SIMPLEX,.55,(30,30,30),1,cv2.LINE_AA)
        p={'name':'A','header':(40,110,135,24),'button':(40,180,50,20),'timer':(0,30),'control':'play a'}
        f=SimpleNamespace(identity=(('prompt','1'),));remember(f,im,p,state_verified=True)
        moved=cv2.warpAffine(im,np.float32([[1,0,0],[0,1,93]]),(600,500),borderValue=(255,255,255))
        found=relocate(f,moved,'A');self.assertEqual(found['header'][1],203)
        duplicate=moved.copy();duplicate[50:74,40:175]=im[110:134,40:175]
        self.assertIsNone(relocate(f,duplicate,'A'))

    def test_supplement_budget_never_calls_third_ocr(self):
        from tests.test_conversation_player_read import Tests,rows
        root=Path(__file__).resolve().parents[1]/'artifacts'
        with tempfile.TemporaryDirectory(dir=root) as folder:
            f=Tests().flow(folder);f.identity=(('prompt','123'),);f.player_layout_identity=f.identity
            f.detector.ui_lines.return_value=[((q-[90,94])*2,t,s) for q,t,s in rows()]
            p={'name':'A','header':(100,100,125,24),'button':(110,190,45,20)}
            with patch('player_pixel_cache.lookup',return_value=None),patch('player_clock_templates.read',return_value=None):
                f.read_player(p);f.read_player(p)
                calls=f.detector.ui_lines.call_count
                with self.assertRaises(PlayerRecognitionLimit):f.read_player(p)
                self.assertEqual(f.detector.ui_lines.call_count,calls)
            self.assertEqual(f.player_supplement_scans,2)

if __name__=='__main__':unittest.main()
