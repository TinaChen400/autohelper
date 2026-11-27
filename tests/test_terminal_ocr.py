import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import cv2
import numpy as np
from playback import read_players
from vision import Detector
from audio_lab.observed_segments import player_window
from audio_lab.capture_recovery import recover_capture
from audio_lab.capture_end_evidence import load_end_confirmation,digest

ROOT=Path(__file__).resolve().parents[1]
FIXTURES=ROOT/'tests/fixtures'
INCIDENT=ROOT/'audio_lab/sessions/integrated_session_20261014_200558_248441'


class TerminalOCRTests(unittest.TestCase):
    def test_oct30_actual_b_thirtyeight_is_not_read_as_thirty(self):
        image=cv2.imread(str(FIXTURES/'oct30_b_timer_unreadable.png'))
        detector=Detector()
        target=SimpleNamespace(button=(1016,737,31,31))
        reading=read_players(detector,image,{'B':target})['B']
        self.assertEqual((reading.current,reading.total),(1,38))
        self.assertEqual(detector.timer_corrections['B']['method'],'independent_literal_timer_fields')

    def test_independent_fields_recover_unreadable_active_progress(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([],None)),fast_ui_ocr=True)
        with patch('playback.glyph_state',return_value='active'),patch(
                'audio_lab.capture_end_evidence.terminal_field_agreement',return_value=(5,38)):
            reading=read_players(detector,np.zeros((80,300,3),np.uint8),
                {'B':SimpleNamespace(button=(5,20,30,30))})['B']
        self.assertEqual((reading.current,reading.total),(5,38))

    def test_verified_new_duration_is_not_replaced_by_history(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([['0:01 / 0:45',.99]],None)),fast_ui_ocr=True,
            timer_history={'B':{'timer':(0,38),'state':'idle','geometry':((80,300),(5,20,30,30))}})
        with patch('playback.glyph_state',return_value='active'),patch(
                'audio_lab.capture_end_evidence.terminal_field_agreement',return_value=(1,45)):
            reading=read_players(detector,np.zeros((80,300,3),np.uint8),
                {'B':SimpleNamespace(button=(5,20,30,30))})['B']
        self.assertEqual((reading.current,reading.total),(1,45))

    def test_uncertain_nineteen_origin_never_seeds_incorrect_ten_seconds(self):
        image=cv2.imread(str(FIXTURES/'idle_nineteen_uncertain_duration.png'))
        reading=read_players(Detector(),image,{'Input':SimpleNamespace(button=(13,14,32,31))})['Input']
        self.assertIsNone(reading.total)
        self.assertEqual(reading.current,0)

    def test_actual_nineteen_at_one_second_does_not_change_to_ten(self):
        image=cv2.imread(str(FIXTURES/'active_nineteen_progress_duration.png'))
        reading=read_players(Detector(),image,{'Input':SimpleNamespace(button=(13,14,32,31))})['Input']
        self.assertEqual((reading.current,reading.total),(1,19))

    def test_uncorroborated_duration_conflict_is_unknown_not_historical_evidence(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([['0:01 / 0:10',.99]],None)),fast_ui_ocr=True,
            timer_history={'Input':{'timer':(0,19),'state':'active','geometry':((80,300),(5,20,30,30))}})
        with patch('playback.glyph_state',return_value='active'),patch('playback.duration_field_consensus',return_value=None):
            reading=read_players(detector,np.zeros((80,300,3),np.uint8),{'Input':SimpleNamespace(button=(5,20,30,30))})['Input']
        self.assertEqual((reading.current,reading.total),(None,None))
        self.assertEqual(detector.timer_history['Input']['timer'],(0,19))

    def test_actual_third_question_nineteen_does_not_change_to_ten(self):
        image=cv2.imread(str(FIXTURES/'active_nineteen_duration.png'))
        detector=Detector()
        reading=read_players(detector,image,{'Input':SimpleNamespace(button=(13,14,32,32))})['Input']
        self.assertEqual((reading.current,reading.total),(0,19))

    def test_actual_active_thirtynine_does_not_change_to_thirty_on_start(self):
        image=cv2.imread(str(FIXTURES/'active_thirtynine_duration.png'))
        detector=Detector()
        reading=read_players(detector,image,{'A':SimpleNamespace(button=(13,14,31,32))})['A']
        self.assertEqual((reading.current,reading.total),(0,39))
        self.assertEqual(detector.timer_corrections['A']['initial'],(0,30))

    def test_actual_third_question_faded_nine_origin_is_recovered_without_text_repair(self):
        image=cv2.imread(str(FIXTURES/'faded_nine_origin.png'))
        detector=Detector()
        reading=read_players(detector,image,{'Input':SimpleNamespace(button=(13,14,32,32))})['Input']
        self.assertEqual((reading.current,reading.total),(0,9))
        self.assertEqual(detector.timer_corrections['Input']['method'],'same_frame_contrast_consensus')

    def test_zero_metadata_confirms_only_idle_origin_never_a_positive_duration(self):
        for state in ('idle','active'):
            def ocr(image,**kwargs):
                return ([['0:00 / 0:00',.99]] if kwargs.get('use_det') is False else [],None)
            detector=SimpleNamespace(ocr=Mock(side_effect=ocr))
            with patch('playback.glyph_state',return_value=state):
                reading=read_players(detector,np.zeros((80,300,3),np.uint8),
                    {'B':SimpleNamespace(button=(5,20,30,30))})['B']
            self.assertIsNone(reading.total)
            self.assertEqual(reading.current,0 if state=='idle' else None)
            self.assertNotIn('B',getattr(detector,'timer_history',{}))

    @classmethod
    def setUpClass(cls):cls.detector=Detector()

    def test_actual_eight_read_as_three_is_reread_from_same_pixels(self):
        image=cv2.imread(str(FIXTURES/'ninth_terminal_input.png'))
        target=SimpleNamespace(button=(12,16,30,30))
        reading=read_players(self.detector,image,{'Input':target})['Input']
        self.assertEqual((reading.state,reading.current,reading.total),('idle',8,8))
        self.assertEqual(self.detector.timer_corrections['Input']['initial'],(3,8))

    def test_actual_terminal_nine_read_as_zero_is_confirmed(self):
        image=cv2.imread(str(FIXTURES/'ninth_terminal_b.png'))
        reading=read_players(self.detector,image,{'B':SimpleNamespace(button=(13,16,30,30))},verify_terminal=True)['B']
        self.assertEqual((reading.state,reading.current,reading.total),('idle',9,9))

    def test_newly_unlocked_duration_uses_multiple_pixel_resamplings(self):
        values=['0:00 / 0:20']+['0:00 / 0:29']*7
        detector=SimpleNamespace(ocr=Mock(side_effect=[([[value,.99]],None) for value in values]))
        with patch('playback.glyph_state',return_value='active'):
            reading=read_players(detector,np.zeros((80,300,3),np.uint8),{'A':SimpleNamespace(button=(5,20,30,30))})['A']
        self.assertEqual((reading.current,reading.total),(0,29))
        self.assertEqual(detector.timer_corrections['A']['confirmed'],(0,29))

    def test_real_partial_pause_is_preserved_instead_of_filled_to_total(self):
        detector=SimpleNamespace(ocr=Mock(return_value=([['0:03 / 0:08',.99]],None)))
        with patch('playback.glyph_state',return_value='idle'):
            reading=read_players(detector,np.zeros((80,300,3),np.uint8),{'Input':SimpleNamespace(button=(5,20,30,30))})['Input']
        self.assertEqual((reading.current,reading.total),(3,8))

    def test_conflicting_reads_stay_unknown_and_do_not_fall_back_to_first_error(self):
        values=['0:03 / 0:08','0:08 / 0:08']*4
        detector=SimpleNamespace(ocr=Mock(side_effect=[([[value,.99]],None) for value in values]))
        with patch('playback.glyph_state',return_value='idle'):
            reading=read_players(detector,np.zeros((80,300,3),np.uint8),{'Input':SimpleNamespace(button=(5,20,30,30))})['Input']
        self.assertIsNone(reading.current)
        self.assertEqual(detector.ocr.call_count,8)

    def test_retained_incident_uses_positive_frame_without_rewriting_pcm_or_journal(self):
        if not (INCIDENT/'end_frame_confirmation.json').exists():self.skipTest('Local incident unavailable')
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            for name in ('whole.wav','timeline.jsonl','capture_status.json','session.json','end_frame_confirmation.json','capture_end_frame.png'):
                shutil.copy2(INCIDENT/name,folder/name)
            before={name:digest(folder/name) for name in ('whole.wav','timeline.jsonl')}
            recover_capture(folder)
            self.assertEqual(before,{name:digest(folder/name) for name in before})
            manifest=json.loads((folder/'clip_manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['estimates']['Input']['end_evidence'],'saved_end_frame_and_successor_active')
            # A genuinely missing near-end sequence cannot borrow an end frame.
            rows=[json.loads(line) for line in (folder/'timeline.jsonl').read_text(encoding='utf-8').splitlines()]
            confirmation=manifest['saved_end_frame_confirmation']
            for row in rows:
                if row['readings']['Input']['state']=='active':row['readings']['Input']['current']=min(3,row['readings']['Input']['current'])
            with self.assertRaises(ValueError):player_window(rows,'Input','A',confirmation)

    def test_changed_capture_or_question_invalidates_retained_frame(self):
        if not (INCIDENT/'end_frame_confirmation.json').exists():self.skipTest('Local incident unavailable')
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            for name in ('whole.wav','timeline.jsonl','session.json','end_frame_confirmation.json','capture_end_frame.png'):
                shutil.copy2(INCIDENT/name,folder/name)
            rows=[json.loads(line) for line in (folder/'timeline.jsonl').read_text(encoding='utf-8').splitlines()]
            metadata=json.loads((folder/'session.json').read_text(encoding='utf-8'))
            self.assertIsNotNone(load_end_confirmation(folder,rows,metadata,38.5))
            self.assertIsNone(load_end_confirmation(folder,rows,{**metadata,'question_marker':[['prompt','other']]},38.5))
            (folder/'whole.wav').write_bytes(b'new attempt')
            self.assertIsNone(load_end_confirmation(folder,rows,metadata,38.5))


if __name__=='__main__':unittest.main()
