import unittest
import numpy as np
from audio_lab.style_stability import normalize_delivery,partition_bounds,attribute_gate


class StabilityTests(unittest.TestCase):
    def test_global_gain_removed_without_flattening_relative_envelope(self):
        t=np.arange(32000)/16000
        y=(np.sin(2*np.pi*200*t)*np.where(t<1,.1,.3)).astype(np.float32)
        a=normalize_delivery(y);b=normalize_delivery(y*.25)
        np.testing.assert_allclose(a,b,atol=2e-7)
        self.assertAlmostEqual(float(np.std(a[16000:])/np.std(a[:16000])),3,places=5)

    def test_silence_nonfinite_and_short_are_rejected(self):
        for y in [np.zeros(32000),np.full(32000,np.nan),np.ones(100)]:
            with self.assertRaises(ValueError):normalize_delivery(y)

    def test_partitions_cover_each_sample_once(self):
        for parts in [2,3]:
            bounds=partition_bounds(123457,parts)
            self.assertEqual(bounds[0][0],0)
            self.assertEqual(bounds[-1][1],123457)
            self.assertTrue(all(a[1]==b[0] for a,b in zip(bounds,bounds[1:])))

    def test_stability_without_gold_never_grants_authority(self):
        for ds in [[.1,.2],[0,0],[.1,-.1],[np.nan]]:
            r=attribute_gate(ds)
            self.assertFalse(r['qualified_for_automatic_preference'])
            self.assertEqual(r['preference'],'Unknown')

    def test_sign_changes_still_block_with_gold(self):
        self.assertFalse(attribute_gate([.1,-.1],independent_gold_validated=True)['qualified_for_automatic_preference'])

if __name__=='__main__':unittest.main()
