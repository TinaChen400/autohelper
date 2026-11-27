import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from escape_hotkey import EscapeHotkey
from workflow import Workflow,PauseUnconfirmed
from rating_reader import dimension_key,read_rating_screen
from remote_ratings import missing_visible_controls


class LiveRegressions(unittest.TestCase):
    def test_missing_overall_row_and_factor_option_are_reobserved_in_place(self):
        rows=[{'key':key,'options':{'Response A':(),'Response B':()}} for key in ('quality','naturalness')]
        rows.append({'key':'factor','options':{'Naturalness':()}})
        model={'quality':{'judgment':'A'},'naturalness':{'judgment':'A'},'overall':{'judgment':'A','dominant_factor':'speaker'}}
        self.assertEqual(missing_visible_controls(rows,model),['factor','overall'])

    def test_rows_above_view_are_navigation_not_internal_ocr_holes(self):
        rows=[{'key':'overall','options':{'Response A':(),'Response B':()}},{'key':'factor','options':{'Naturalness':()}}]
        model={'quality':{'judgment':'A'},'overall':{'judgment':'A','dominant_factor':'naturalness'}}
        self.assertEqual(missing_visible_controls(rows,model),[])
    def test_escape_press_is_latched_after_key_is_released(self):
        listener=object.__new__(EscapeHotkey)
        listener.lock=threading.Lock();listener.pressed=threading.Event()
        event=threading.Event();listener.arm(event);listener.received()
        self.assertTrue(event.is_set());self.assertTrue(listener.pressed.is_set())
        listener.disarm();listener.pressed.clear();listener.received()
        self.assertFalse(listener.pressed.is_set())

    def test_new_task_does_not_inherit_previous_escape(self):
        listener=object.__new__(EscapeHotkey)
        listener.lock=threading.Lock();listener.pressed=threading.Event()
        listener.arm(threading.Event());listener.received()
        next_event=threading.Event();listener.arm(next_event)
        self.assertFalse(next_event.is_set());self.assertFalse(listener.pressed.is_set())

    def test_failed_optional_pause_waits_for_actual_successor_end_without_clicks(self):
        flow=object.__new__(Workflow);clock=[0.]
        flow.targets={'A':SimpleNamespace(button=(1,1,20,20)),'B':SimpleNamespace(button=(30,1,20,20))}
        flow.known_readings={};flow.quiet_players=Mock(side_effect=PauseUnconfirmed('pause uncertain'))
        flow.page_snapshot=Mock(return_value=np.zeros((60,100,3),np.uint8))
        flow.mouse=Mock();flow.status=Mock();flow.log=Mock()
        flow.mouse.wait_observation.side_effect=lambda s:clock.__setitem__(0,clock[0]+s)
        def state(image,box):return 'active' if clock[0]<1 and box[0]==1 or 1<=clock[0]<2 and box[0]==30 else 'idle'
        with patch('workflow.time.monotonic',side_effect=lambda:clock[0]),patch('workflow.glyph_state',side_effect=state):
            flow.finish_supplemental_playback()
        self.assertGreater(clock[0],2);flow.mouse.click_box.assert_not_called()
        self.assertEqual(flow.log.call_args.args[0],'replay_idle_confirmed')

    def test_optional_completion_never_ignores_unreadable_icons(self):
        flow=object.__new__(Workflow);clock=[0.]
        flow.targets={'A':SimpleNamespace(button=(1,1,20,20))}
        flow.known_readings={'A':SimpleNamespace(total=1)}
        flow.quiet_players=Mock(side_effect=PauseUnconfirmed())
        flow.page_snapshot=Mock(return_value=np.zeros((60,100,3),np.uint8))
        flow.mouse=Mock();flow.status=Mock();flow.log=Mock()
        flow.mouse.wait_observation.side_effect=lambda s:clock.__setitem__(0,clock[0]+s)
        with patch('workflow.time.monotonic',side_effect=lambda:clock[0]),patch('workflow.glyph_state',return_value='unknown'):
            with self.assertRaises(PauseUnconfirmed):flow.finish_supplemental_playback()

    def test_large_remote_form_is_not_downsampled(self):
        detector=Mock();detector.fast_ui_ocr=True
        detector.rating_lines.return_value=[]
        image=np.full((1000,1800,3),255,np.uint8)
        with patch('rating_reader.enclosed_form_boxes',return_value=[(100,350,1500,600)]),patch('rating_reader.selected_button_lines',return_value=[]):
            read_rating_screen(detector,image)
        self.assertEqual(detector.rating_lines.call_args.args[0].shape,image.shape)

    def test_selected_factor_long_label_accepts_unique_one_character_ocr_error(self):
        self.assertEqual(dimension_key('Persona Likeness (Speaker Simllarity)'),'speaker')
        self.assertIsNone(dimension_key('How similar does the generated voice sound compared to the reference speaker'))
        self.assertIsNone(dimension_key('Response 8'))
