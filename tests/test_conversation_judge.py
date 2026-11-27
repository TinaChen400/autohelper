import json,unittest
from audio_lab.conversation_judge import parse_judgments,KEYS

class AudioJudgmentTests(unittest.TestCase):
    def answers(self):
        return {k:{'judgment':('Human recording' if k=='human_a' else 'AI-generated') if k.startswith('human_') else 'B','reason':'Audible evidence','uncertainty':'medium'} for k in KEYS}
    def test_sources_independent(self):
        r=parse_judgments(json.dumps(self.answers()))
        self.assertEqual(r['human_a']['judgment'],'真人'); self.assertEqual(r['human_b']['judgment'],'AI')
    def test_missing_dimension_rejected(self):
        d=self.answers(); del d['responsiveness']
        with self.assertRaises(ValueError):parse_judgments(json.dumps(d))
    def test_flat_needs_separate_audio_evidence(self):
        d={k:v['judgment'] for k,v in self.answers().items()}
        with self.assertRaises(ValueError):parse_judgments(json.dumps(d))
        self.assertEqual(parse_judgments(json.dumps(d),dict.fromkeys(KEYS,'Audio model evidence'))['overall']['judgment'],'B')
    def test_duplicate_json_rejected(self):
        text=json.dumps(self.answers())
        with self.assertRaises(ValueError):parse_judgments(text[:-1]+',"overall":{"judgment":"A"}}')
    def test_empty_evidence_rejected(self):
        d=self.answers(); d['human_a']['reason']=''
        with self.assertRaises(ValueError):parse_judgments(json.dumps(d))
    def test_unknown_is_not_a_tie(self):
        d=self.answers(); d['responsiveness'].update(judgment='Unknown',uncertainty='high')
        self.assertEqual(parse_judgments(json.dumps(d))['responsiveness']['judgment'],'Unknown')
