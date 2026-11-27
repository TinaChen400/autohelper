import unittest
import json,tempfile
from pathlib import Path
from audio_lab.direct_delivery_notes import supplementary_profile


class SupplementaryProfileTests(unittest.TestCase):
    def test_verified_inventory_survives_heading_punctuation_ocr(self):
        identity=[['prompt','123'],['run','456']]
        keys=['responsiveness','naturalness','overall','human_a','human_b']
        observed={'identity':identity,'schema_guard_complete':True,'required_keys':keys,
            'rating_items':[{'key':key} for key in keys],'rationale_required':True,
            'lines':[{'text':'Rationale for.Overall Preference * (minimum 50 characters)','score':.97}]}
        self.assertIsNotNone(supplementary_profile(observed,identity))
        observed['rating_items']=observed['rating_items'][:-1]
        self.assertIsNone(supplementary_profile(observed,identity))
        observed['rating_items']=[{'key':key} for key in keys]
        observed['rationale_required']=False
        self.assertIsNone(supplementary_profile(observed,identity))

    def test_four_field_question_does_not_request_a_responsiveness_vote(self):
        from audio_lab.local_conversation_review import requested_criteria
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            folder=Path(tmp);identity=[['prompt','123'],['run','456']]
            (folder/'identity.json').write_text(json.dumps(identity))
            observed={'identity':identity,'schema_guard_complete':True,
                      'required_keys':['naturalness','overall','human_a','human_b'],
                      'lines':[{'score':.99,'text':'Compare the two conversations Rationale for Overall Preference'}]}
            (folder/'question_instructions.json').write_text(json.dumps(observed))
            self.assertEqual(requested_criteria(folder),('naturalness','overall'))
            observed['identity']=[['prompt','other']]
            (folder/'question_instructions.json').write_text(json.dumps(observed))
            self.assertEqual(requested_criteria(folder),('responsiveness','naturalness','overall'))

    def test_requires_matching_complete_five_field_question(self):
        identity=[['prompt','123'],['run','456']]
        observed={'identity':identity,'schema_guard_complete':True,
                  'required_keys':['responsiveness','naturalness','overall','human_a','human_b'],
                  'lines':[{'score':.99,'text':'Compare the two conversations Rationale for Overall Preference'}]}
        self.assertIsNotNone(supplementary_profile(observed,identity))
        four={**observed,'required_keys':['naturalness','overall','human_a','human_b']}
        self.assertIsNotNone(supplementary_profile(four,identity))
        self.assertIsNone(supplementary_profile(observed,[['prompt','999']]))
        self.assertIsNone(supplementary_profile({**observed,'required_keys':['overall']},identity))
        self.assertIsNone(supplementary_profile({**observed,'schema_guard_complete':False},identity))
