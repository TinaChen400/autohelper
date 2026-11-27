import copy,unittest
from audio_lab.compact_conversation_context import compact_context


class ContextTests(unittest.TestCase):
    def test_keeps_complete_transcript_and_turns_without_duplicate_segment_arrays(self):
        row={'A':{'transcription':{'text':'Full transcript.','segments':[{'text':'Full transcript.'}]},
            'delivery_measurements':{'turns':[{'start':0.,'end':1.234567,'speaker':0}], 'limits':['estimated']},
            'estimated_turns':{'turns':[{'start':0.,'end':1.234567}],'speaker_identities_verified':False}}}
        before=copy.deepcopy(row);result=compact_context(row)
        self.assertEqual(row,before)
        self.assertEqual(result['A']['asr_text_unverified'],'Full transcript.')
        self.assertEqual(result['A']['delivery_turns'],[{'start':0.,'end':1.235,'speaker':0}])
        self.assertNotIn('segments',result['A'])
        self.assertFalse(result['A']['speaker_clustering']['speaker_identities_verified'])

    def test_does_not_invent_missing_turn_evidence(self):
        result=compact_context({'B':{}})['B']
        self.assertEqual(result['delivery_turns'],[])
        self.assertEqual(result['asr_text_unverified'],'')
