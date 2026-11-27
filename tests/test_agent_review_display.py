import hashlib,json,tempfile,unittest
from pathlib import Path
from agent_review_display import load_review
from types import SimpleNamespace
from unittest.mock import Mock,patch

class AgentDisplayTests(unittest.TestCase):
    def test_submitted_record_shows_next_question_instead_of_old_rationale(self):
        from agent_review_display import install
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);(p/'agent_online_review.json').write_text('{}')
            flow=SimpleNamespace(folder=p,direct_audio_review=True,identity=[])
            app=SimpleNamespace(conversation_workflow=flow,root=Mock(),top_result=Mock(),
                                status=Mock(),human_status=Mock(),conversation_summary=Mock())
            install(app)
            tick=app.root.after.call_args.args[1]
            row={'stage':'submitted','choice':'B','text':'previous question rationale'}
            with patch('agent_review_display.load_review',return_value=row),\
                 patch('compact_ui.show_conversation_result'),\
                 patch('compact_ui.show_conversation_phase') as phase:
                tick()
            self.assertTrue(flow.agent_submission_observed)
            phase.assert_called_once_with(app,'next_question_verifying')
            self.assertEqual(app.top_result.set.call_args.args[0],'本题已提交，正在接续下一题。')

    def test_only_this_questions_audio_and_notes_can_be_displayed(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);identity=[['prompt','12345678'],['run','31219']]
            for name in 'AB':(p/(name+'.wav')).write_bytes(name.encode())
            (p/'direct_audio_sections.json').write_text('{}')
            row={'basis':'agent_online_audio_review','automatic_submit_allowed':False,'question_identity':identity,
                'choice':'A','stage':'typing','text':'A uses more varied emphasis in the replies, which makes the exchange feel more engaged.',
                'audio_sha256':{n:hashlib.sha256(n.encode()).hexdigest() for n in 'AB'},
                'source_notes_sha256':hashlib.sha256((p/'direct_audio_sections.json').read_bytes()).hexdigest()}
            path=p/'agent_online_review.json';path.write_text(json.dumps(row))
            self.assertEqual(load_review(p,identity)['choice'],'A')
            self.assertIsNone(load_review(p,[['prompt','99999999'],['run','31219']]))
            row['automatic_submit_allowed']=True;path.write_text(json.dumps(row))
            self.assertIsNone(load_review(p,identity))
            row['automatic_submit_allowed']=False;path.write_text(json.dumps(row));(p/'B.wav').write_bytes(b'changed')
            self.assertIsNone(load_review(p,identity))
