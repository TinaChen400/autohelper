import unittest
from audio_lab.segment_session import terminal_audio_end


class RecordedTailBoundaryTests(unittest.TestCase):
    def test_later_system_audio_does_not_extend_completed_player(self):
        gaps = [(35.94, 36.21), (38.87, 39.0)]
        self.assertAlmostEqual(terminal_audio_end(gaps, 39, 26.285, 9,
                               complete=True, observed_end=35.88), 36.04)

    def test_internal_gap_cannot_replace_missing_end_silence(self):
        with self.assertRaises(ValueError):
            terminal_audio_end([(30, 31)], 39, 26.285, 9,
                               complete=True, observed_end=35.88)

    def test_visual_end_does_not_excuse_truncated_pcm(self):
        with self.assertRaises(ValueError):
            terminal_audio_end([(34.8, 35)], 35, 26.285, 9,
                               complete=True, observed_end=35.88)

    def test_advertised_trailing_silence_is_preserved(self):
        self.assertEqual(terminal_audio_end([(33, 39)], 39, 26.285, 9,
                         complete=True, observed_end=35.88), 35.285)
