import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from audio_lab.local_conversation_review import review
from tests.test_blind_conflict_review import evidence


class BlindIntegrationTests(unittest.TestCase):
    def test_fast_review_assesses_each_recording_and_dimension_independently(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as tmp:
            folder=Path(tmp);e=evidence();e.update(state='complete',audio_sha256={})
            e['conversation_context']['B']['delivery_measurements']['turns'][0]['gap_after_previous_speaker_seconds']=.8
            for name in ('A','B'):
                (folder/(name+'.wav')).write_bytes(name.encode())
                e['audio_sha256'][name]=hashlib.sha256(name.encode()).hexdigest()
            (folder/'acoustic_evidence.json').write_text(json.dumps(e))
            first={'judgments':{k:{'judgment':'A','uncertainty':'low','reason':'first-position vote'}
                   for k in ('responsiveness','naturalness','overall')},'model':'qwen3:8b','model_digest':'test'}
            def assess(evidence,name,criterion):
                values={'responsiveness':{'A':3,'B':1},'naturalness':{'A':1,'B':3},'overall':{'A':3,'B':3}}
                return {'score':values[criterion][name],'uncertainty':'low','reason':'criterion-specific observation','model_digest':'test'}
            with patch('audio_lab.local_conversation_review.audio_input',return_value=np.zeros(16000)), \
                 patch('audio_lab.local_conversation_review.compare',return_value=first) as initial, \
                 patch('audio_lab.local_conversation_review.request'), \
                 patch('audio_lab.local_conversation_review.speech_evidence',return_value={'speech_fraction':.5}), \
                 patch('audio_lab.source_activity.speech_evidence',return_value={'speech_fraction':.5}), \
                 patch('audio_lab.label_free_conversation_review.request'), \
                 patch('audio_lab.label_free_conversation_review.assess',side_effect=assess) as independent:
                result=review(folder,best_effort=True)
            self.assertEqual(independent.call_count,6)
            initial.assert_not_called()
            self.assertEqual(result['judgments']['responsiveness']['judgment'],'A')
            self.assertEqual(result['judgments']['naturalness']['judgment'],'B')
            self.assertEqual(result['judgments']['overall']['judgment'],'Both Good')
            self.assertEqual(result['position_guard'],'website_labels_excluded_from_model_inputs')
            self.assertTrue((folder/'label_free_assessments.json').exists())
