import json,tempfile,unittest
from pathlib import Path
from agent_review_display import review_payload


class ReviewDisplaySchemaTests(unittest.TestCase):
    def test_review_panel_keeps_all_actual_required_items(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp)
            required=['naturalness','overall','human_a','human_b']
            (p/'submission_schema.json').write_text(json.dumps({'required_keys':required}))
            (p/'conversation_review.json').write_text(json.dumps({'judgments':{
                'naturalness':{'judgment':'Unknown'},'overall':{'judgment':'Unknown'},
                'human_a':{'judgment':'AI'},'human_b':{'judgment':'真人'}}}))
            row={'choice':'B','criterion_choices':{'naturalness':'B','human_a':'真人'}}
            result=review_payload(p,row)
            self.assertEqual(result['required_keys'],required)
            self.assertEqual(result['answers_present'],required)
            self.assertEqual(result['judgments']['human_a']['judgment'],'AI')
            (p/'submission_schema.json').write_text(json.dumps({'required_keys':['overall']}))
            self.assertEqual(review_payload(p,row)['required_keys'],['overall'])
