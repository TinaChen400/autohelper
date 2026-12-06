import unittest
from pathlib import Path
from v2_ui_evidence_audit import prior_mouse_hash_matches

class ExactUiAuditTests(unittest.TestCase):
 def setUp(self):
  self.source=(Path(__file__).resolve().parents[1]/'human_mouse.py').read_text(encoding='utf-8')
  self.expected='a885d007f4f10fa4523939cfa9321236f719495148ef98111d5a91965045ac54'
 def test_actual_two_optional_hooks_reproduce_recorded_five_level_source_hash(self):
  self.assertTrue(prior_mouse_hash_matches(self.source,self.expected))
 def test_any_additional_behavior_change_or_missing_hook_is_rejected(self):
  for source in (self.source.replace('pace=rng.uniform(.28,.36)','pace=rng.uniform(.01,.02)'),
                 self.source+'\n# another change\n',self.source.replace('planner=getattr','changed=getattr')):
   self.assertFalse(prior_mouse_hash_matches(source,self.expected))
 def test_another_expected_hash_is_not_treated_as_compatible(self):
  self.assertFalse(prior_mouse_hash_matches(self.source,'0'*64))
 def test_validator_edit_itself_has_only_the_documented_exact_inverse(self):
  from v2_ui_evidence_audit import prior_checker_hash_matches
  source=(Path(__file__).resolve().parents[1]/'scripts/check_original_audio_regressions.py').read_text(encoding='utf-8')
  expected='22edee6b236cacbb8df48739f73d80f5b8eb2dc5bbba82dbbb7541928b7f83e7'
  self.assertTrue(prior_checker_hash_matches(source,expected))
  self.assertFalse(prior_checker_hash_matches(source+'\n# unexpected change\n',expected))
