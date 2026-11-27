import tempfile
import unittest
import json
from pathlib import Path
from conversation_best_effort import complete_candidates


class BestEffortTests(unittest.TestCase):
    def test_conflict_never_falls_back_to_first_ab_vote(self):
        original=self.sample();original['judgments']['overall']={'judgment':'Unknown','reason':'order_conflict_or_insufficient_evidence'}
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'reasoning_AB.json').write_text(json.dumps({'judgments':{'overall':{'judgment':'A'}}}))
            result,_=complete_candidates(original,folder)
        self.assertEqual(result['judgments']['overall']['judgment'],'Unknown')

    def sample(self):
        return {'state':'uncertain','judgments':{
            'responsiveness':{'judgment':'A'},'naturalness':{'judgment':'B'},
            'overall':{'judgment':'B'},'human_a':{'judgment':'Unknown'},'human_b':{'judgment':'AI'}},
            'source_evidence':{'models':{'pella':{'inputs':{'A':{'median_fake_score':.0206}}}}}}

    def test_native_candidate_completes_estimate_without_rewriting_original(self):
        original=self.sample()
        with tempfile.TemporaryDirectory() as folder:result,decisions=complete_candidates(original,folder)
        self.assertEqual(result['judgments']['human_a']['judgment'],'真人')
        self.assertEqual(result['state'],'candidate_ready')
        self.assertFalse(result['validated_for_live_auto_submit'])
        self.assertEqual(original['judgments']['human_a']['judgment'],'Unknown')
        self.assertEqual(set(decisions),{'human_a'})

    def test_missing_audio_evidence_does_not_invent_a_source(self):
        original=self.sample();original['source_evidence']={}
        with tempfile.TemporaryDirectory() as folder:result,decisions=complete_candidates(original,folder)
        self.assertEqual(result['judgments']['human_a']['judgment'],'Unknown')
        self.assertEqual(decisions,{})

    def test_mismatched_audio_hash_cannot_supply_a_guess(self):
        original=self.sample();original['audio_sha256']={'A':'current'}
        original['source_evidence']['inputs']={'A':{'sha256':'other'}}
        with tempfile.TemporaryDirectory() as folder:_,decisions=complete_candidates(original,folder)
        self.assertEqual(decisions,{})
