"""Same-run native frames reproduce bounded navigation and anchor re-reads."""
import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2,numpy as np
from vision import Detector
from conversation_fast_start import reference_start_view,restore_reference_anchors
from conversation_reference import reference_panel_read,reference_rows

FIX=Path(__file__).parent/'fixtures/nov27_live_fast_repair'

class LiveFastRepairTests(unittest.TestCase):
    def test_verified_rubric_with_unreadable_controls_is_not_a_slow_generic_fallback(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov27_reference_speed/header.png'))
        a={'name':'A','header':(727,775,114,16),'button':(735,867,51,21),
           'control':'play a','timer':(93,93)}
        with tempfile.TemporaryDirectory() as tmp:
            flow=SimpleNamespace(folder=Path(tmp),identity=(),detector=Detector(),hwnd=1,
                mouse=Mock(),grab=lambda h:(image,None),scroll_page=Mock())
            with patch('conversation_auto.player_rows',return_value={'A':a}), \
                 patch('conversation_reference.reread_reference_rows',return_value={}):
                self.assertIsNone(reference_start_view(flow))
            self.assertTrue(flow.reference_start_blocked)
            audit=json.loads((flow.folder/'fast_start_diagnostics.json').read_text())
            self.assertEqual(audit['reason'],'native_reference_controls_incomplete')
            flow.mouse.click_box.assert_not_called()

    def test_second_short_upward_correction_keeps_fast_route(self):
        images=[cv2.imread(str(FIX/name)) for name in ('bottom.png','partial_top.png','header.png')]
        with tempfile.TemporaryDirectory() as tmp:
            flow=SimpleNamespace(folder=Path(tmp),identity=(),detector=Detector(),hwnd=1,
                mouse=Mock(),grab=Mock(side_effect=[(im,None) for im in images]),scroll_page=Mock())
            result=reference_start_view(flow)
            self.assertIsNotNone(result)
            self.assertTrue({'Reference1','Reference2'}<=result[2].keys())
            self.assertEqual([c.kwargs['notches'] for c in flow.scroll_page.call_args_list],[24,6])
            audit=json.loads((flow.folder/'fast_start_diagnostics.json').read_text())
            self.assertEqual(audit['state'],'ready')

    def test_duplicate_reads_of_same_A_heading_do_not_disable_panel_rescue(self):
        detector=Detector();image=cv2.imread(str(FIX/'header.png'))
        lines=detector.ui_lines(image,max_aspect=18)
        heading=next(row for row in lines if row[1].replace(' ','').lower()=='conversationa')
        refined,box=reference_panel_read(detector,image,lines+[heading])
        self.assertIsNotNone(box)
        self.assertEqual(set(reference_rows(refined,image)),{'Reference1','Reference2'})

    def test_pixel_miss_uses_current_small_panel_not_full_find(self):
        image=cv2.imread(str(FIX/'header.png'));detector=Detector()
        lines=detector.ui_lines(image,max_aspect=18)
        local,_=reference_panel_read(detector,image,lines)
        players=reference_rows(local,image)
        changed=image.copy()
        # A one-pixel codec difference invalidates exact row reuse, while the
        # actual saved labels/icons/timers still supply current OCR evidence.
        for p in players.values():
            x,y,w,h=p['header'];changed[y-2,x,0]^=1
        with tempfile.TemporaryDirectory() as tmp:
            flow=SimpleNamespace(folder=Path(tmp),identity=(('prompt','15097899'),('run','31462')),
                detector=detector,mouse=SimpleNamespace(interference_count=0),hwnd=1,
                grab=lambda h:(changed,None),same_identity_pixels=Mock(return_value=True),find=Mock())
            restore_reference_anchors(flow,(image,lines,players),0)
            saved=json.loads((flow.folder/'reference_anchor_restore.json').read_text())
            self.assertTrue(saved['local_panel_read'])
            self.assertEqual(set(saved['restored']),{'Reference1','Reference2'})
            flow.find.assert_not_called()

    def test_missing_badge_keeps_exit_reason_and_frame(self):
        image=cv2.imread(str(FIX/'partial_top.png'))
        with tempfile.TemporaryDirectory() as tmp:
            flow=SimpleNamespace(folder=Path(tmp),identity=(),detector=Detector(),hwnd=1,
                mouse=Mock(),grab=lambda h:(image,None),scroll_page=Mock())
            self.assertIsNone(reference_start_view(flow))
            audit=json.loads((flow.folder/'fast_start_diagnostics.json').read_text())
            self.assertEqual(audit['reason'],'badge_missing_after_bounded_top_navigation')
            self.assertTrue((flow.folder/'fast_start_failed.png').exists())
