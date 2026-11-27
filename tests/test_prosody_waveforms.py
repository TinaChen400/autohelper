"""Signal-level metamorphic checks; synthetic tones do not validate preference."""
import unittest
import numpy as np
from audio_lab.delivery_features import measure


class ProsodyWaveformTests(unittest.TestCase):
    def waveform(self,modulated=False,gain=1):
        t=np.arange(6*16000)/16000
        frequency=180*(2**((3*np.sin(2*np.pi*2*t))/12)) if modulated else np.full_like(t,180)
        phase=2*np.pi*np.cumsum(frequency)/16000
        return (gain*.1*(np.sin(phase)+.25*np.sin(2*phase))).astype(np.float32)

    def features(self,audio):
        return measure(audio,[{'start':0,'end':6,'speaker':0}],{'regions':[{'start':0,'end':6}]})['turns'][0]

    def test_local_contours_distinguish_flat_and_modulated_pitch(self):
        flat=self.features(self.waveform());varied=self.features(self.waveform(True))
        self.assertGreater(flat['prosody']['flat_local_window_fraction'],varied['prosody']['flat_local_window_fraction']+.5)
        self.assertGreater(varied['estimated_pitch_iqr_semitones'],flat['estimated_pitch_iqr_semitones']+2)

    def test_gain_does_not_create_pitch_expression(self):
        a=self.features(self.waveform(True));b=self.features(self.waveform(True,.25))
        self.assertAlmostEqual(a['estimated_pitch_iqr_semitones'],b['estimated_pitch_iqr_semitones'],places=2)
        self.assertAlmostEqual(a['prosody']['flat_local_window_fraction'],b['prosody']['flat_local_window_fraction'],places=2)

    def test_between_turn_silence_is_not_reported_as_within_turn_pause(self):
        audio=self.waveform()
        result=measure(audio,[{'start':0,'end':2,'speaker':0},{'start':3,'end':6,'speaker':1}],
                       {'regions':[{'start':0,'end':2},{'start':3,'end':6}]})
        self.assertEqual(result['turns'][0]['within_turn_pauses']['count'],0)
        self.assertEqual(result['turns'][1]['within_turn_pauses']['count'],0)
        self.assertEqual(result['turns'][1]['gap_after_previous_speaker_seconds'],1)
