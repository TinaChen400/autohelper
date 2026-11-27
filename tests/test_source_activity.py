import unittest
from audio_lab.source_activity import guard_candidate


class SpeechGuardTests(unittest.TestCase):
    def test_noise_is_not_evidence_of_an_ai_voice(self):
        item={'judgment':'AI','supporting_windows':[{'start':0,'end':4}]}
        result=guard_candidate(item,{'speech_fraction':0.,'regions':[]})
        self.assertEqual(result['judgment'],'Unknown')
        self.assertEqual(item['judgment'],'AI')

    def test_synthesis_peak_needs_speech_in_each_supporting_window(self):
        item={'judgment':'AI','supporting_windows':[{'start':0,'end':4},{'start':2,'end':6}]}
        activity={'speech_fraction':.7,'regions':[{'start':3,'end':8}]}
        self.assertEqual(guard_candidate(item,activity)['judgment'],'Unknown')
        activity['regions']=[{'start':0,'end':8}]
        self.assertEqual(guard_candidate(item,activity)['judgment'],'AI')

    def test_human_candidate_still_needs_enough_speech(self):
        self.assertEqual(guard_candidate({'judgment':'human'},{'speech_fraction':.1,'regions':[]})['judgment'],'Unknown')
