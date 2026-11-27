import copy
import unittest
from audio_lab.source_policy import candidate,calibrate,metrics,screening_passed,apply_profile

P={'fake_threshold':.9,'human_ceiling':.1,'active_min':.5,'cluster_seconds':6.,'human_coverage_min':.5}


def sample(scores,active=1.):
    return {'windows':[{'start':i*2.,'end':i*2.+4.,'fake_score':value,'energy_active_fraction':active}
                       for i,value in enumerate(scores)]}


class SourcePolicyTests(unittest.TestCase):
    def test_local_synthetic_region_cannot_be_hidden_by_whole_clip_median(self):
        result=candidate(sample([.001,.001,.999,.998,.001,.001,.001]),P)
        self.assertEqual(result['judgment'],'AI')
        self.assertEqual(result['bounds_seconds'],[4.,10.])

    def test_low_activity_or_isolated_peak_is_not_positive_cluster(self):
        self.assertNotEqual(candidate(sample([.99,.99],active=.2),P)['judgment'],'AI')
        self.assertNotEqual(candidate(sample([.001,.99,.001,.001]),P)['judgment'],'AI')

    def test_negative_requires_coverage_and_enough_windows(self):
        self.assertEqual(candidate(sample([.001,.002,.003]),P)['judgment'],'human')
        self.assertEqual(candidate(sample([.001]),P)['judgment'],'Unknown')

    def test_calibration_takes_development_only(self):
        cases={'real':{'label':'human','sample':sample([.001]*4)},
               'ai':{'label':'AI','sample':sample([.999]*4)}}
        before=copy.deepcopy(cases);parameters,result=calibrate(cases)
        self.assertEqual(cases,before)
        self.assertEqual(result['wrong_count'],0)
        self.assertFalse(screening_passed(result)) # Two clips are not validation.
        changed={'real':{'label':'AI','sample':cases['real']['sample']}}
        metrics(changed,parameters)
        self.assertEqual(calibrate(cases)[0],parameters)

    def test_stale_implementation_or_normalization_blocks_profile(self):
        profile={'heldout_screening_passed':True,'source':{'revision':'pinned'},
                 'implementation_sha256':'hash','normalization_methods':['RMS'],'parameters':P}
        report={'implementation_sha256':'hash','models':{'pella':{'source':{'revision':'pinned'},
                 'normalization':{'A':'RMS'},'inputs':{'A':sample([.001]*4)}}}}
        self.assertEqual(apply_profile(report,profile)['candidates']['A']['judgment'],'human')
        report['implementation_sha256']='changed'
        self.assertEqual(apply_profile(report,profile)['state'],'unqualified')
