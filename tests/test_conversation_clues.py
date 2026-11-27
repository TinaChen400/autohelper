import tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
from conversation_clues import build,from_report,CRITERIA

class ClueTests(unittest.TestCase):
    def test_failed_preference_still_exposes_timestamped_notes_and_every_definition(self):
        result={'judgments':{'overall':{'judgment':'Unknown'}},'task_profile':{'required_answers':['overall']}}
        notes={'A':[{'start':81,'end':86,'text':'The tone is confrontational.'}],
               'B':[{'start':81,'end':88,'text':'The delivery is energetic and incredulous.'}]}
        with patch('audio_lab.overall_delivery_review.current_sources',return_value=({}, {}, notes,'')):
            text=build('.',result)
        for _,title,meaning,_ in CRITERIA:self.assertIn(title,text);self.assertIn(meaning,text)
        self.assertIn('A 81',text);self.assertIn('B 81',text);self.assertIn('带惊讶或质疑',text)
        self.assertIn('没有这一项的专项依据',text)
        self.assertNotIn('总体偏好：Both Good',text)

    def test_unbound_audio_does_not_expose_old_notes_as_current_evidence(self):
        with patch('audio_lab.overall_delivery_review.current_sources',side_effect=ValueError('changed audio')):
            text=build('.',{})
        self.assertIn('未通过录音绑定检查',text)

    def test_reading_report_never_starts_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'conversation_review.json';path.write_text(json.dumps({'judgments':{}}))
            with patch('audio_lab.overall_delivery_review.current_sources',return_value=({}, {}, {},'')), \
                    patch('audio_lab.local_reasoner.request',side_effect=AssertionError('No model request')):
                text=from_report(path)
            self.assertEqual((path.parent/'criterion_clues.txt').read_text(encoding='utf-8'),text)
