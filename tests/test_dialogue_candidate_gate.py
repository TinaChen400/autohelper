import unittest
from audio_lab.benchmark_dialogue_candidate import vote

class CandidateGateTests(unittest.TestCase):
    def test_missing_invalid_or_ambiguous_rewards_never_create_a_preference(self):
        for scores in ({},{'A':1.0},{'A':float('nan'),'B':0},
                       {'A':1,'B':float('inf')},{'A':1.0,'B':1.05},{'A':None,'B':0}):
            self.assertEqual(vote(scores),'Unknown')

    def test_preference_follows_recording_scores_after_a_label_swap(self):
        self.assertEqual(vote({'A':1.0,'B':0.0}),'A')
        self.assertEqual(vote({'A':0.0,'B':1.0}),'B')
