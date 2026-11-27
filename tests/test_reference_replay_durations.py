import unittest
from conversation_listening import background_replays,initial_replays,requested_short_replays

class ReferenceDurationTests(unittest.TestCase):
    def test_four_recorded_inputs_only_replay_valid_conversation_pair(self):
        durations={'Reference1':21,'Reference2':6,'A':48,'B':50}
        original=dict(durations)
        for actions in (background_replays(durations),initial_replays(durations),
                        requested_short_replays({'players':['A']},durations)):
            self.assertEqual({a.player for a in actions},{'A','B'})
            self.assertTrue(all(0<=a.start<a.end<=durations[a.player] for a in actions))
        self.assertEqual(durations,original)

    def test_references_cannot_replace_missing_or_invalid_b(self):
        for durations in ({'Reference1':21,'Reference2':6,'A':48},
                          {'Reference1':21,'Reference2':6,'A':48,'B':0},
                          {'A':48,'B':float('nan')},{'A':48,'B':50,'unrecognized':2}):
            for fn in (initial_replays,background_replays):
                with self.assertRaises(ValueError):fn(durations)
