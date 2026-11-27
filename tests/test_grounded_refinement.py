import unittest
from conversation_listening import judgment_replays
from audio_lab.grounded_refinement import relations


class RefinementTests(unittest.TestCase):
    def test_numeric_relations_follow_audio_order(self):
        row=lambda fraction:{'speech_activity':{'speech_fraction':fraction},'internal_gap_total_seconds':1.,
            'internal_gap_count':2,'max_internal_gap_seconds':.5,'near_peak_fraction':.00001}
        evidence={'acoustic_observations':{'clean':row(.8),'broken':row(.3)},
            'durations':{'clean':10.,'broken':10.},'utmos':{'clean':{'score':3.},'broken':{'score':1.}},
            'quality':{'clean':{'MOS_SIG':3.},'broken':{'MOS_SIG':2.}}}
        forward=relations(evidence,('clean','broken'));reverse=relations(evidence,('broken','clean'))
        self.assertEqual(forward[0]['numeric_relation'],'A > B')
        self.assertEqual(reverse[0]['numeric_relation'],'A < B')
        self.assertEqual(forward[0]['A'],reverse[0]['B'])

    def test_one_request_adds_at_most_one_recheck_per_player(self):
        actions=judgment_replays({'players':['A','B']},{'A':27,'B':90})
        self.assertEqual([x.id for x in actions],['A_judgment_recheck','B_judgment_recheck'])
        self.assertEqual([x.end for x in actions],[27.,45.])
        with self.assertRaises(ValueError):judgment_replays({'players':['A','A']},{'A':27,'B':27})
