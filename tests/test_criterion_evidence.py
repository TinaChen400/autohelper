import copy,json,unittest
from audio_lab.criterion_evidence import payload
from tests.test_blind_conflict_review import evidence
from audio_lab.blind_conflict_review import recording_payload


class CriterionEvidenceTests(unittest.TestCase):
    def test_fidelity_ranks_cannot_change_response_or_naturalness_inputs(self):
        original=evidence();changed=copy.deepcopy(original)
        changed['utmos']['A']['score']=1;changed['quality']['A']['MOS_SIG']=1
        changed['utmos']['B']['score']=5;changed['quality']['B']['MOS_SIG']=5
        for criterion in ('responsiveness','naturalness'):
            self.assertEqual(payload(original,('A','B'),criterion),payload(changed,('A','B'),criterion))
            self.assertEqual(recording_payload(original,'A',(criterion,)),recording_payload(changed,'A',(criterion,)))
        self.assertNotEqual(payload(original,('A','B'),'overall'),payload(changed,('A','B'),'overall'))

    def test_silence_passage_comparison_is_not_reaction_evidence(self):
        cue={'phrase':'the same sentence','facts':{'A':'leaves a longer pause here','B':'keeps the phrase closer together'},'limit':'not reaction timing'}
        data=payload(evidence(),('A','B'),'responsiveness',[cue])
        self.assertNotIn('localized_passage_comparisons',data)
        self.assertNotIn('MOS_SIG',json.dumps(data))
        reversed=payload(evidence(),('B','A'),'naturalness',[cue])
        self.assertEqual(reversed['localized_passage_comparisons'][0]['facts']['A'],cue['facts']['B'])


if __name__=='__main__':unittest.main()
