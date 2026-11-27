import json,shutil,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from conversation_form_prefetch import ensure_analysis_observation
from audio_lab.conversation_pipeline import run_for_question

RUN=Path(__file__).resolve().parents[1]/'artifacts/conversation_auto/20261127_211713_783816'

class AnalysisObservationTests(unittest.TestCase):
    def test_real_failure_instructions_reach_correct_pipeline_without_transcript(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            for name in ('identity.json','question_instructions.json'):
                shutil.copyfile(RUN/name,folder/name)
            identity=json.loads((folder/'identity.json').read_text())
            path=ensure_analysis_observation(SimpleNamespace(folder=folder,identity=identity))
            data=json.loads(path.read_text())
            self.assertEqual(data['observation_source'],'bound_question_instructions')
            self.assertFalse(data['spoken_transcript_available'])
            self.assertEqual(data['lines'],json.loads((RUN/'question_instructions.json').read_text())['lines'])
            with patch('audio_lab.direct_delivery_notes.run',return_value={'state':'reached_audio_analysis'}) as notes:
                self.assertEqual(run_for_question(folder)['state'],'reached_audio_analysis')
                notes.assert_called_once_with(folder)
            # Audit originals remain unmodified, including their missing input.
            self.assertFalse((RUN/'rationale_transcript_observation.json').exists())

    def test_other_question_or_incomplete_schema_is_rejected(self):
        for complete,identity in ((False,[['prompt','16454625'],['run','31435']]),
                                  (True,[['prompt','99999999'],['run','31435']])):
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp)
                (folder/'question_instructions.json').write_text(json.dumps({
                    'identity':identity,'schema_guard_complete':complete,'lines':[{'text':'Overall Preference','score':1}]}))
                with self.assertRaises(RuntimeError):
                    ensure_analysis_observation(SimpleNamespace(folder=folder,identity=[['prompt','16454625'],['run','31435']]))

    def test_existing_observation_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);path=folder/'rationale_transcript_observation.json'
            path.write_bytes(b'{"lines":[],"original":true}')
            ensure_analysis_observation(SimpleNamespace(folder=folder,identity=[]))
            self.assertEqual(path.read_bytes(),b'{"lines":[],"original":true}')

if __name__=='__main__':unittest.main()
