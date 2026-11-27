import unittest
import numpy as np
from audio_lab.source_detector_compare import windows,energy_activity


class SourceWindowTests(unittest.TestCase):
    def test_full_coverage_includes_irregular_tail(self):
        for size in (32000,64000,112000,455200):
            bounds=windows(size)
            self.assertEqual(bounds[0][0],0)
            self.assertEqual(bounds[-1][1],size)
            self.assertTrue(all(a<b<=size for a,b in bounds))
            self.assertTrue(all(right[0]<=left[1] for left,right in zip(bounds,bounds[1:])))

    def test_silent_window_is_not_speech_evidence(self):
        self.assertEqual(energy_activity(np.zeros(64000,np.float32)),0)
        self.assertAlmostEqual(energy_activity(np.r_[np.zeros(48000),np.full(16000,.1)]),.25)

    def test_gap_making_stride_rejected(self):
        with self.assertRaises(ValueError):windows(100000,stride=5)
        with self.assertRaises(ValueError):windows(0)

    def test_activity_is_invariant_to_ordinary_volume_changes(self):
        rng=np.random.default_rng(42)
        audio=np.r_[np.zeros(3200),rng.normal(0,.003,16000),rng.normal(0,.05,16000)].astype(np.float32)
        self.assertEqual(energy_activity(audio),energy_activity(audio*.5))
        self.assertEqual(energy_activity(audio),energy_activity(audio*2))
