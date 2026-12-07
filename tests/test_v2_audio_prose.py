import json,unittest
from pathlib import Path
from v2_joint_audio_notes import parse

class AudioProseTests(unittest.TestCase):
 def test_casual_reason_preserves_problem_without_versions(self):
  from v2_reason_style import normalize,valid,GUIDANCE
  text="A sounds a little hesitant when moving on to a solution, so I'd pick B."
  self.assertEqual(normalize(text,'B'),text);self.assertTrue(valid(text))
  self.assertIn('omit praise',GUIDANCE)
  self.assertEqual(normalize("Neither version has a significant speaking fault, but B's tone is more fitting for reassurance and solutions.",'B'),
                   "B's tone is more fitting for reassurance and solutions.")
  self.assertEqual(normalize("A's tone is slightly hesitant, while B transitions more smoothly.",'B'),
                   "A's tone is slightly hesitant, so I'd pick conversation B.")
  reason="A sounds a little hesitant when moving on to a solution, while B transitions more smoothly."
  self.assertEqual(normalize(reason,'B'),"A sounds a little hesitant when moving on to a solution, so I'd pick B.")
  negated="A does not sound hesitant when moving on to a solution, while B transitions more smoothly."
  self.assertEqual(normalize(negated,'B'),negated)
  self.assertEqual(normalize('Both versions use short pauses, with no clear difference in rhythm.','Both Good'),
                   'Both conversations use short pauses, with no clear difference in rhythm.')

 def test_actual_complete_observations_preserved_without_generation(self):
  proof=json.loads((Path(__file__).parent/'fixtures/dec07_v2_audio_prose/evidence.json').read_text())
  self.assertEqual(parse(proof['raw']),proof['observations'])
  for value in parse(proof['raw']).values():self.assertIn(value,proof['raw'])

 def test_missing_or_ambiguous_observations_are_rejected(self):
  for raw in [
   'A: The pace sounds measured. B sounds encouraging and clear.',
   "A: The pace sounds measured. B's tone sounds steady. It sounds fine overall.",
   "A: The pace sounds measured. B's tone sounds steady. B sounds better overall.",
   "A: The pace sounds measured. The tone sounds steady. B is clearer while A hesitates.",
   "A: The pace sounds measured. B's tone sounds steady. B is clearer while A hesitates. A: duplicate.",
   'A: The pace sounds measured. A: duplicate. B: The tone sounds clear. contrast: B is clearer while A hesitates.',
  ]:
   with self.subTest(raw=raw),self.assertRaises(ValueError):parse(raw)
