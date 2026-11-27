import json,unittest
from pathlib import Path
from conversation_form import automatic_submission_allowed,KEYS,NARRATOR_KEYS

class SubmissionSchemaTests(unittest.TestCase):
    def test_actual_narrator_record_is_not_blocked_by_unasked_responsiveness(self):
        root=Path(__file__).resolve().parents[1]
        result=json.loads((root/'artifacts/conversation_auto/20261112_165444_892324/conversation_review.json').read_text(encoding='utf-8'))
        answers={k:v['judgment'] for k,v in result['judgments'].items() if v['judgment']!='Unknown'}
        screen={'rows':[{'key':k} for k in NARRATOR_KEYS],'single_narrator':True}
        self.assertEqual(result['judgments']['responsiveness']['judgment'],'Unknown')
        self.assertTrue(automatic_submission_allowed(result,answers,screen,allow_candidates=True))
        self.assertFalse(automatic_submission_allowed(result,answers,screen,allow_candidates=False))
        screen['single_narrator']=False
        self.assertFalse(automatic_submission_allowed(result,answers,screen,allow_candidates=True))
        screen['rows']=[{'key':k} for k in KEYS]
        self.assertFalse(automatic_submission_allowed(result,answers,screen,allow_candidates=True))

    def test_narrator_comment_does_not_invent_two_people_responding(self):
        from conversation_rationale import reason
        r={'judgments':{k:{'judgment':'Both Good'} for k in ('overall','naturalness','responsiveness')}}
        text=reason(r,{'overall':'Both Good'},single_narrator=True)
        self.assertNotIn('respond',text);self.assertGreaterEqual(len(text),50)

if __name__=='__main__':unittest.main()
