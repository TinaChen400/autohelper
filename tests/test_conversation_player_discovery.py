from pathlib import Path
import unittest
from unittest.mock import Mock
import cv2
import numpy as np

from conversation_auto import ConversationAuto,player_rows,read_start_identity
from conversation_ocr import reread_player_rows
from vision import Detector


class PlayerDiscoveryTests(unittest.TestCase):
    def test_rating_choices_are_not_rescanned_as_missing_audio_players(self):
        def line(text,x,y):return (np.array([[x,y],[x+80,y],[x+80,y+18],[x,y+18]]),text,.99)
        detector=Mock()
        lines=[line('Conversation A',600,300),line('Conversation A',600,360),
               line('Both Good',800,300)]
        self.assertEqual(reread_player_rows(detector,np.zeros((600,1000,3),np.uint8),lines,{}),lines)
        detector.ui_lines.assert_not_called()

    def test_top_uses_native_badge_before_repeating_scroll_and_page_ocr(self):
        flow=object.__new__(ConversationAuto)
        image=np.zeros((800,1200,3),np.uint8)
        players={'A':{'header':(100,200,90,20)}}
        flow.observe=Mock(return_value=(image,[],players));flow.scroll_page=Mock();flow.mouse=Mock()
        flow.detector=Mock()
        flow.detector.read_question_marker.return_value=(('prompt','13471540'),('run','27117'))
        flow.detector.last_marker_lines=[(None,'Prompt #13471540 Run #27117',.99)]
        self.assertIs(flow.top()[0],image)
        flow.observe.assert_called_once();flow.scroll_page.assert_not_called()

    def test_start_replaces_partial_wrong_prompt_before_playback(self):
        detector=Mock()
        detector.read_question_marker.return_value=(('prompt','13471527'),('run','27117'))
        detector.last_marker_lines=[(None,'Prompt #13471527 Run #27117',.99)]
        identity,lines=read_start_identity(detector,object(),[(None,'Prompt 913471527 Rum #27117',.91)])
        self.assertEqual(dict(identity),{'prompt':'13471527','run':'27117'})
        self.assertIs(lines,detector.last_marker_lines)
        self.assertTrue(detector.read_question_marker.call_args.kwargs['fresh'])

    def test_complete_page_read_also_receives_native_verification(self):
        detector=Mock()
        detector.read_question_marker.return_value=(('prompt','13471527'),('run','27117'))
        identity,_=read_start_identity(detector,object(),[(None,'Prompt #913471527 Run #27117',.99)])
        self.assertEqual(dict(identity)['prompt'],'13471527')

    def test_live_pixels_recover_missing_dark_control_or_heading(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov11_conversation_players.png'))
        detector=Detector()
        lines=detector.ui_lines(image,max_aspect=24)
        for missing in ('resume',):
            with self.subTest(missing=missing):
                broken=[entry for entry in lines if
                        ''.join(c for c in entry[1].lower() if c.isalpha())!=missing]
                self.assertNotIn('A',player_rows(broken,image))
                recovered=reread_player_rows(detector,image,broken,player_rows(broken,image))
                self.assertEqual(player_rows(recovered,image)['A']['timer'],(2,81))

    def test_completed_player_recovers_heading_or_dark_play_label(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov11_conversation_identity.png'))
        detector=Detector();lines=detector.ui_lines(image,max_aspect=24)
        for missing in ('conversationa','playa'):
            with self.subTest(missing=missing):
                broken=[entry for entry in lines if
                        ''.join(c for c in entry[1].lower() if c.isalpha())!=missing]
                self.assertNotIn('A',player_rows(broken,image))
                recovered=reread_player_rows(detector,image,broken,player_rows(broken,image))
                self.assertEqual(player_rows(recovered,image)['A']['timer'],(57,57))

    def test_find_uses_top_result_without_scrolling_past_a(self):
        flow=object.__new__(ConversationAuto)
        image=np.zeros((500,800,3),np.uint8)
        player={'button':(100,150,50,20),'name':'A'}
        flow.observe=Mock(return_value=(image,[],{}))
        flow.top=Mock(return_value=(image,[],{'A':player}))
        flow.mouse=Mock();flow.scroll_page=Mock()
        self.assertIs(flow.find('A')[1],player)
        self.assertEqual(flow.observe.call_count,1)
        flow.scroll_page.assert_not_called()

    def test_unreadable_a_does_not_search_down_through_the_form(self):
        flow=object.__new__(ConversationAuto)
        frame=(np.zeros((500,800,3),np.uint8),[],{})
        flow.observe=Mock(return_value=frame);flow.top=Mock(return_value=frame)
        flow.mouse=Mock();flow.scroll_page=Mock()
        with self.assertRaisesRegex(RuntimeError,'Conversation A'):flow.find('A')
        flow.scroll_page.assert_not_called()
        self.assertLessEqual(flow.observe.call_count,2)
