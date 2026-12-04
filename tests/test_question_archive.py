import json,tempfile,unittest
from pathlib import Path
from question_archive import build,save_question_snapshot


class QuestionArchiveTests(unittest.TestCase):
    def put(self,path,data):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data),encoding='utf-8')

    def test_questions_and_attempts_are_kept_separate_without_reading_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.put(root/'assets/task_type_snapshots/overall_preference_rationale.json',{
                'id':'overall_preference_rationale','name':'整体偏好理由题','profile_ids':['known']})
            for name,prompt,run in [('first','12345','11111'),('retry','12345','11111'),('new_run','12345','22222')]:
                folder=root/'artifacts/conversation_auto'/name
                self.put(folder/'identity.json',[['prompt',prompt],['run',run]])
                self.put(folder/'task_profile.json',{'id':'known','required_answers':['overall']})
                self.put(folder/'conversation_review.json',{'judgments':{'overall':{'judgment':'A'}},'audio_sha256':{'A':'recorded-hash'}})
                (folder/'A.wav').write_bytes(b'not a WAV; history must never open or decode this')
            index=build(root,persist=True)
            self.assertEqual(len(index['questions']),2)
            question=next(q for q in index['questions'] if q['identity']['run']=='11111')
            self.assertEqual(question['attempt_count'],2)
            self.assertEqual(question['latest']['audio_sha256'],{'A':'recorded-hash'})
            # Refresh writes one index, not a per-question fsync storm.
            self.assertEqual(len(list((root/'artifacts/question_history').glob('*.json'))),1)
            saved=save_question_snapshot(root,question)
            first=json.loads(saved.read_text(encoding='utf-8'))
            self.assertEqual(first['attempt_count'],2)
            self.assertTrue((root/'artifacts/question_history/type_snapshots').is_dir())

    def test_copied_verified_text_is_not_claimed_as_this_attempt_readback(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'artifacts/conversation_auto/retry'
            self.put(folder/'identity.json',{'prompt':'12345','run':'11111'})
            self.put(folder/'overall_rationale.json',{'state':'filled_verified','text':'old owned text'})
            index=build(root)
            self.assertFalse(index['questions'][0]['latest']['readback_verified_in_this_attempt'])
