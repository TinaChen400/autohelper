import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from audio_lab.independent_conversation_assessment import resolve,qualified_fallback,MODELS


class AssessmentTests(unittest.TestCase):
 def row(self,score,uncertainty='medium'):return {'score':score,'uncertainty':uncertainty}
 def test_swap_inverts_preference_without_changing_evidence(self):
  self.assertEqual(resolve(self.row(4),self.row(2)),'A')
  self.assertEqual(resolve(self.row(2),self.row(4)),'B')
 def test_good_and_bad_ties_require_supported_scores(self):
  self.assertEqual(resolve(self.row(3),self.row(3)),'Both Good')
  self.assertEqual(resolve(self.row(1),self.row(1)),'Both Bad')
  self.assertEqual(resolve(self.row(2),self.row(2)),'Unknown')
 def test_missing_or_uncertain_assessments_never_force_selection(self):
  self.assertEqual(resolve(self.row(-1),self.row(4)),'Unknown')
  self.assertEqual(resolve(self.row(4,'high'),self.row(2)),'Unknown')
 def test_fallback_requires_fresh_complete_controls_and_installed_model_digests(self):
  with tempfile.TemporaryDirectory() as folder:
   target=Path(folder)/'artifacts/independent_assessment_audit';target.mkdir(parents=True)
   rows=[{'case':str(case),'criterion':key,'expected':'A','assessments':[
       {**self.row(3),'model':model},{**self.row(1),'model':model}]}
       for case in range(8) for key,model in MODELS.items()]
   digests={model:model+'-weights' for model in set(MODELS.values())}
   report={'rows':rows,'implementation_sha256':'fresh','model_digests':digests}
   path=target/'controls_with_context.json'
   with patch('audio_lab.independent_conversation_assessment.implementation_fingerprint',return_value='fresh'), \
        patch('audio_lab.independent_conversation_assessment.request',return_value={'models':[{'name':m,'digest':d} for m,d in digests.items()]}):
    path.write_text(json.dumps(report));self.assertTrue(qualified_fallback(folder))
    rows[0]['assessments'][1]['score']=3
    path.write_text(json.dumps(report));self.assertFalse(qualified_fallback(folder))
