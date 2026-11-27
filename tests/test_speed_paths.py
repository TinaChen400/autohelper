import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np

from playback import read_players
from vision import Detector,Target


class SpeedPathsTests(unittest.TestCase):
    def test_one_and_two_second_clips_need_observed_playback_and_end_samples(self):
        from playback import Reading,Segment
        for seconds in (1,2):
            with self.subTest(seconds=seconds):
                segment=Segment()
                segment.observe(Reading('idle',seconds,seconds),0)
                self.assertFalse(segment.done)
                segment.observe(Reading('active',0,seconds),.1)
                segment.observe(Reading('idle',seconds,seconds),seconds+.1)
                self.assertFalse(segment.done)
                segment.observe(Reading('idle',seconds,seconds),seconds+.3)
                self.assertTrue(segment.done)

    def test_visible_third_control_keeps_input_search_even_with_ab_text(self):
        detector=object.__new__(Detector);detector.ocr=Mock(return_value=([],None))
        detector.ui_lines=Mock(return_value=[]);detector.refine_marker_lines=Mock(return_value=[])
        targets={name:Target(name,(x,20,20,10),(x,90,20,20),'idle',1)
            for name,x in (('A',10),('B',200))}
        detector.include_locked=lambda image,lines,found,issues:(found,issues)
        with patch('vision.player_buttons',return_value=[((), 'idle')]*3), \
                patch('vision.associate',return_value=(targets,[])), \
                patch('vision.classify_task',return_value=(('A','B'),['positive'])):
            detector._detect(np.zeros((200,400,3),np.uint8))
        detector.ocr.assert_called_once()

    def test_positive_ab_evidence_skips_expensive_missing_input_ocr(self):
        detector=object.__new__(Detector);detector.ocr=Mock()
        detector.ui_lines=Mock(return_value=[])
        detector.refine_marker_lines=Mock(return_value=[])
        targets={name:Target(name,(x,20,20,10),(x,90,20,20),'idle',1)
            for name,x in (('A',10),('B',200))}
        detector.include_locked=lambda image,lines,found,issues:(found,issues)
        with patch('vision.player_buttons',return_value=[((), 'idle'),((), 'idle')]),patch('vision.associate',return_value=(targets,[])), \
                patch('vision.classify_task',return_value=(('A','B'),['positive'])):
            found,_,_=detector._detect(np.zeros((200,400,3),np.uint8))
        self.assertEqual(set(found),{'A','B'})
        detector.ocr.assert_not_called()

    def test_timer_timeout_retries_read_once_without_input(self):
        from remote_timer import read_timer_retry
        from recovery_policy import OCRUnavailable
        image=np.zeros((20,30,3),np.uint8);engine=Mock()
        with patch('screen_ocr.timer_text_lines',side_effect=[OCRUnavailable('timeout'),['ok']]) as read:
            self.assertEqual(read_timer_retry(engine,image),['ok'])
            self.assertEqual(read.call_count,2)
        with patch('screen_ocr.timer_text_lines',side_effect=OCRUnavailable('timeout')) as read:
            with self.assertRaises(OCRUnavailable):read_timer_retry(engine,image)
            self.assertEqual(read.call_count,2)

    def test_prerequisite_overrides_existing_idle_target(self):
        detector=object.__new__(Detector)
        target=Target('B',(100,20,20,10),(100,90,20,20),'idle',1)
        quad=np.array([[125,20],[210,20],[210,30],[125,30]])
        with patch('vision.player_buttons',return_value=[]),patch('vision.associate',return_value=({},[])):
            targets,_=detector.include_locked(np.full((200,400,3),145,np.uint8),
                [(quad,'Play Response A first',.99)],{'A':target,'B':target},[])
        self.assertEqual(targets['B'].state,'locked')

    def test_pale_locked_placeholder_needs_no_timer_but_unlock_reads_again(self):
        target=Target('B',(),(10,20,20,20),'locked',1)
        image=np.full((80,200,3),145,np.uint8)
        detector=SimpleNamespace(ocr=Mock(return_value=([('0:00/0:01',.99)],None)))
        with patch('playback.glyph_state',return_value='idle'):
            self.assertEqual(read_players(detector,image,{'B':target})['B'].state,'locked')
            detector.ocr.assert_not_called()
            image[20:40,10:30]=30
            self.assertEqual(read_players(detector,image,{'B':target})['B'].total,1)

    def test_identical_ui_pixels_reuse_text_changed_pixels_do_not(self):
        detector=object.__new__(Detector);detector.ocr=Mock()
        image=np.zeros((20,30,3),np.uint8)
        with patch('screen_ocr.ui_text_lines',return_value=['text']) as read:
            self.assertEqual(detector.ui_lines(image),['text'])
            detector.ui_lines(image.copy());self.assertEqual(read.call_count,1)
            image[0,0]=1;detector.ui_lines(image);self.assertEqual(read.call_count,2)

    def test_unchanged_short_timer_is_reused_changed_timer_is_reread(self):
        image=np.zeros((80,200,3),np.uint8)
        target=Target('A',(),(10,20,20,20),'idle',1)
        detector=SimpleNamespace(ocr=Mock(return_value=([('0:00/0:01',.99)],None)))
        with patch('playback.glyph_state',return_value='idle'):
            self.assertEqual(read_players(detector,image,{'A':target})['A'].total,1)
            read_players(detector,image.copy(),{'A':target})
            self.assertEqual(detector.ocr.call_count,1)
            image[20,60]=1
            detector.ocr.return_value=([('0:01/0:01',.99)],None)
            reading=read_players(detector,image,{'A':target})['A']
            self.assertEqual((reading.current,reading.total),(1,1))
            # Changed pixels require two agreeing literal-clock observations.
            self.assertEqual(detector.ocr.call_count,3)
            read_players(detector,image.copy(),{'A':target})
            self.assertEqual(detector.ocr.call_count,3)

    def test_terminal_verification_cannot_reuse_nonverified_cache(self):
        image=np.zeros((80,200,3),np.uint8)
        target=Target('A',(),(10,20,20,20),'idle',1)
        detector=SimpleNamespace(ocr=Mock(return_value=([('0:00/0:01',.99)],None)))
        with patch('playback.glyph_state',return_value='idle'):
            read_players(detector,image,{'A':target})
            read_players(detector,image,{'A':target},verify_terminal=True)
            self.assertGreater(detector.ocr.call_count,1)

    def test_unreadable_short_timer_is_never_cached_as_success(self):
        image=np.zeros((80,200,3),np.uint8)
        target=Target('A',(),(10,20,20,20),'idle',1)
        detector=SimpleNamespace(ocr=Mock(return_value=([],None)))
        with patch('playback.glyph_state',return_value='idle'):
            self.assertIsNone(read_players(detector,image,{'A':target})['A'].total)
            count=detector.ocr.call_count
            read_players(detector,image,{'A':target})
            self.assertGreater(detector.ocr.call_count,count)

    def test_timer_ocr_preserves_address_and_offsets_body(self):
        from screen_ocr import timer_text_lines
        image=np.zeros((100,200,3),np.uint8)
        quad=np.array([[1,2],[5,2],[5,6],[1,6]])
        with patch('screen_ocr.ui_text_lines',return_value=[(quad,'x',.99)]) as read:
            rows=timer_text_lines(Mock(),image)
        self.assertEqual(read.call_args_list[0].kwargs['max_aspect'],100)
        self.assertEqual(read.call_args_list[1].kwargs['max_aspect'],42)
        self.assertEqual(rows[1][0][0,1],18)
