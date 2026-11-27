"""Regression fixtures cropped from a real stopped live run, not rendered UI."""
import unittest
from pathlib import Path
from types import SimpleNamespace
import cv2
from player_timeline_state import progress_marker
from player_visual_profiles import remember_control,identify_control,button_mask,same_text_pixels


class NativeTimelineTests(unittest.TestCase):
    def test_actual_failed_resume_with_hand_pointer_keeps_one_control_label(self):
        from player_visual_profiles import load
        image=cv2.imread(str(Path(__file__).parent/'fixtures/native_resume_hand_recovery.png'))
        anchor={'name':'B','button':(23,88,36,14)}
        self.assertEqual(identify_control(load(SimpleNamespace()),image,anchor)[0],'resume')
        self.assertEqual(button_mask(image,anchor)[0].shape,(9,41))
    def test_genuine_terminal_without_cursor_requires_measured_near_end(self):
        from player_pixel_cache import remember
        from player_timeline_state import read
        image=cv2.imread(str(Path(__file__).parent/'fixtures/native_terminal_play_row.png'))
        p={'name':'A','header':(14,10,99,19),'button':(20,83,44,20),'timer':(0,76),'control':'play a'}
        f=SimpleNamespace(identity=(('prompt','16453578'),),player_read_history={'A':{'current':75,'control':'pause'}})
        remember(f,image,p)
        self.assertEqual(read(f,image,p)['timer'],(76,76))
        f.player_read_history['A']['current']=12
        self.assertIsNone(read(f,image,p))

    def test_hand_pointer_below_pause_is_not_a_second_text_line(self):
        from player_visual_profiles import load
        image=cv2.imread(str(Path(__file__).parent/'fixtures/native_pause_hand_row.png'))
        p={'name':'A','button':(23,87,34,13)}
        self.assertEqual(identify_control(load(SimpleNamespace()),image,p)[0],'pause')
        self.assertLessEqual(button_mask(image,p)[0].shape[0],11)

    def test_completed_recording_reuse_expires_on_manual_input(self):
        from player_pixel_cache import remember
        from player_timeline_state import read
        image=cv2.imread(str(Path(__file__).parent/'fixtures/native_terminal_play_row.png'))
        p={'name':'A','header':(14,10,99,19),'button':(20,83,44,20),'timer':(64,76),'control':'play a'}
        f=SimpleNamespace(identity=(('prompt','16453578'),),completed_player_epochs={'A':3},
            mouse=SimpleNamespace(interference_count=3,check_context=lambda **k:None),player_read_history={})
        remember(f,image,p)
        self.assertEqual(read(f,image,p)['timer_source'],'completed_recording_state_reuse')
        f.mouse.interference_count=4
        self.assertIsNone(read(f,image,p))

    def test_codec_edges_do_not_turn_same_header_or_pause_into_new_layout(self):
        root=Path(__file__).parent/'fixtures';a=cv2.imread(str(root/'native_pause_before_codec.png'));b=cv2.imread(str(root/'native_pause_after_codec.png'))
        self.assertTrue(same_text_pixels(a[20:39,24:123],b[20:39,24:123]))
        header_b=cv2.imread(str(root/'native_header_b.png'))
        self.assertFalse(same_text_pixels(a[20:39,24:123],header_b))
        p={'name':'A','header':(24,20,99,19),'button':(30,93,44,20),'timer':(0,33),'control':'pause'}
        flow=SimpleNamespace();remember_control(flow,a,p)
        self.assertEqual(identify_control([{'controls':flow.player_control_templates}],b,p)[0],'pause')

    def test_gray_compressed_marker_is_still_measured(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/native_faded_marker_row.png'))
        p={'name':'A','header':(24,20,99,19),'button':(30,93,44,20),'timer':(7,33),'control':'pause'}
        result=progress_marker(image,p)
        self.assertIsNotNone(result)
        self.assertTrue(7<=result[0]*33<=8)

    def test_hover_pointer_tail_is_not_part_of_play_label(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/native_play_hover_row.png'))
        p={'name':'A','header':(24,20,99,19),'button':(30,93,44,20),'timer':(33,33),'control':'play a'}
        mask,_=button_mask(image,p)
        self.assertLessEqual(mask.shape[0],12)
        self.assertLessEqual(mask.shape[1],45)

    def test_marker_on_segment_separator_is_not_lost(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/native_pause_separator_row.png'))
        p={'name':'A','header':(24,20,99,19),'button':(31,96,50,16),'timer':(28,33),'control':'pause'}
        result=progress_marker(image,p)
        self.assertIsNotNone(result)
        self.assertTrue(27.5<=result[0]*33<=28.75)

    def test_resume_and_pause_do_not_include_background_or_timer_digits(self):
        root=Path(__file__).parent/'fixtures';resume=cv2.imread(str(root/'native_resume_row.png'))
        pause=cv2.imread(str(root/'native_pause_row.png'));later=cv2.imread(str(root/'native_pause_separator_row.png'))
        p={'name':'A','header':(24,20,99,19),'button':(31,96,50,16),'timer':(0,33),'control':'resume'}
        flow=SimpleNamespace();remember_control(flow,resume,p)
        self.assertEqual(identify_control([{'controls':flow.player_control_templates}],resume,p)[0],'resume')
        remember_control(flow,pause,{**p,'control':'pause'})
        self.assertEqual(identify_control([{'controls':flow.player_control_templates}],later,p)[0],'pause')

if __name__=='__main__':unittest.main()
