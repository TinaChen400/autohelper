import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch

from conversation_form import apply_listening_review,automatic_submission_allowed,bind_rationale_requirements,KEYS
from conversation_rationale import review_signature,new_bound_review
from conversation_comment_writer import generate,listening_review
from conversation_auto import ConversationAuto,RationaleReviewReady


class RationaleReviewResumeTests(unittest.TestCase):
    def test_agent_mode_does_not_type_unreviewed_model_rationale(self):
        from types import SimpleNamespace
        from conversation_rationale import complete,RationaleBlocked
        flow=SimpleNamespace(agent_assisted_submit=True,folder=Path('unused'),mouse=Mock())
        with patch('conversation_comment_writer.listening_review',return_value=None):
            with self.assertRaises(RationaleBlocked):complete(flow,{}, {'overall':'A'},None,{})
        flow.mouse.type_ascii.assert_not_called()

    def test_agent_submit_arms_listener_on_legacy_audio_route(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flow=ConversationAuto.__new__(ConversationAuto)
            flow.folder=Path(tmp);flow.direct_audio_review=False;flow.agent_assisted_submit=True
            self.assertTrue(flow.prepare_online_review_wait({'responsiveness':'Both Good'},
                ['responsiveness','naturalness','overall','human_a','human_b']))
            self.assertTrue(flow.rationale_review_pending)
            self.assertEqual(flow.rationale_review_missing_keys,{'naturalness','overall'})

    def test_known_overall_does_not_hide_missing_naturalness(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flow=ConversationAuto.__new__(ConversationAuto);flow.folder=Path(tmp);flow.direct_audio_review=True
            self.assertTrue(flow.prepare_online_review_wait({'overall':'B'},['naturalness','overall','human_a']))
            self.assertEqual(flow.rationale_review_missing_keys,{'naturalness'})
            self.assertFalse(flow.prepare_online_review_wait({'overall':'B','naturalness':'B'},
                                                             ['naturalness','overall','human_a']))

    def test_review_arriving_before_wait_registration_is_not_lost(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flow=ConversationAuto.__new__(ConversationAuto)
            flow.folder=Path(tmp);flow.direct_audio_review=True;flow.identity=(('prompt','123'),('run','456'))
            with patch('conversation_rationale.new_bound_review',return_value=True):
                with self.assertRaises(RationaleReviewReady):flow.prepare_online_review_wait({})

    def test_unresolved_audio_notes_arm_automatic_review_arrival(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flow=ConversationAuto.__new__(ConversationAuto);flow.folder=Path(tmp);flow.direct_audio_review=True
            self.assertTrue(flow.prepare_online_review_wait({}))
            self.assertTrue(flow.rationale_review_pending)
            self.assertIsNone(flow.rationale_review_signature)
            complete=ConversationAuto.__new__(ConversationAuto);complete.direct_audio_review=True
            self.assertFalse(complete.prepare_online_review_wait({'overall':'B'}))
            self.assertFalse(getattr(complete,'rationale_review_pending',False))

    def test_source_disagreement_cannot_silently_skip_overall_rationale(self):
        import numpy as np
        from conversation_form import fill_and_submit
        image=np.full((800,1200,3),255,np.uint8)
        answers=dict(zip(KEYS,('Both Good','A','B','AI','真人')))
        rows=[{'key':k,'selected':v,'selection_state':'selected','options':{}}
              for k,v in zip(KEYS,('Both Good','A','B','AI','AI'))]
        screen={'rows':rows,'submit_boxes':[(900,700,80,20)],'submit_enabled':False}
        callback=Mock();commit=Mock();mouse=Mock()
        with patch('conversation_form.checked_screen',return_value=screen),patch('conversation_form.check_bound'):
            fill_and_submit(None,lambda:image,mouse,(image,screen),answers,commit,
                            submit=False,before_ready=callback)
        callback.assert_called_once_with(image,screen)
        mouse.click_box.assert_not_called();commit.assert_not_called()

    def test_review_ready_reuses_same_question_without_starting_another_task(self):
        from types import SimpleNamespace
        from conversation_auto import start_conversation
        event=Mock();event.is_set.return_value=False;send=Mock()
        first=Mock();first.folder=Path('saved_question');first.run.side_effect=RationaleReviewReady()
        first.identity=(('prompt','123'),('run','456'));first.identity_patch=None
        second=Mock();second.run.return_value=False
        app=SimpleNamespace(select_window=Mock(return_value=1),activate=Mock(),detector=Mock(),
                            conversation_auto_submit=False,start_task=lambda work:work(event,send))
        with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',side_effect=[first,second]):
            start_conversation(app)
        self.assertEqual(second.resume_source,first.folder)
        self.assertEqual(second.expected_start_identity,first.identity)
        self.assertEqual(send.call_args_list.count(unittest.mock.call('conversation_reset',1)),2)

    def case(self,folder):
        identity=[['prompt','16841876'],['run','31289']]
        for n in 'AB':(folder/(n+'.wav')).write_bytes(n.encode())
        hashes={n:hashlib.sha256(n.encode()).hexdigest() for n in 'AB'}
        (folder/'identity.json').write_text(json.dumps(identity))
        result={'audio_sha256':hashes,'state':'candidate_ready','judgments':{
            k:{'judgment':v} for k,v in zip(KEYS,('Both Good','A','A','AI','真人'))}}
        (folder/'conversation_review.json').write_text(json.dumps(result))
        row={'basis':'explicit_user_listening_review','question_identity':identity,'audio_sha256':hashes,
             'choice':'B','text':'I prefer B because its emotion fits the words better, although A sounds clearer and smoother.'}
        return identity,result,row

    def test_five_field_review_changes_overall_and_uses_matching_prose_only(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);identity,result,row=self.case(p)
            (p/'user_rationale.json').write_text(json.dumps(row))
            answers={k:v['judgment'] for k,v in result['judgments'].items()}
            updated,filled=apply_listening_review(result,answers,listening_review(p,result))
            self.assertEqual(filled['overall'],'B')
            self.assertEqual(filled['naturalness'],'A')
            self.assertEqual(filled['human_a'],'AI');self.assertEqual(filled['human_b'],'真人')
            self.assertEqual(answers['overall'],'A')
            self.assertEqual(generate(p,updated,filled),row['text'])
            from conversation_rationale import generate_text
            with patch('audio_lab.conversation_passage_evidence.review') as passages:
                self.assertEqual(generate_text(p,identity,updated,filled,[]),row['text'])
            passages.assert_not_called()

    def test_resume_requires_new_record_and_matching_question_and_recordings(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);identity,result,row=self.case(p)
            self.assertFalse(new_bound_review(p,identity,None))
            (p/'user_rationale.json').write_text(json.dumps(row))
            self.assertTrue(new_bound_review(p,identity,None))
            self.assertFalse(new_bound_review(p,identity,None,required_any={'naturalness'}))
            signature=review_signature(p)
            self.assertFalse(new_bound_review(p,identity,signature))
            self.assertFalse(new_bound_review(p,[['prompt','99999999'],['run','31289']],None))
            (p/'B.wav').write_bytes(b'different')
            self.assertFalse(new_bound_review(p,identity,None))

    def test_waiting_flow_resumes_without_clicking_or_replaying(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.folder=Path('unused');flow.identity=[];flow.rationale_review_pending=True
        flow.rationale_review_signature=None;flow.event=Mock();flow.event.wait.return_value=False
        flow.mark_phase=Mock();flow.grab=Mock();flow.mouse=Mock()
        with patch('conversation_rationale.new_bound_review',return_value=True):
            with self.assertRaises(RationaleReviewReady):flow.wait_for_manual_submit()
        flow.grab.assert_not_called();flow.mouse.click_box.assert_not_called()
        flow.mark_phase.assert_called_once_with('await_rationale_review')

    def test_new_required_rationale_form_does_not_promote_unqualified_candidates(self):
        screen={'rows':[{'key':k} for k in KEYS]}
        lines=[(None,'Rationale for Overall Preference (minimum 50 characters)',.99)]
        bind_rationale_requirements(screen,lines)
        result={'state':'candidate_ready'}
        answers=dict(zip(KEYS,('Both Good','A','B','AI','真人')))
        self.assertFalse(automatic_submission_allowed(result,answers,screen,allow_candidates=True))
        legacy={'rows':screen['rows']}
        self.assertTrue(automatic_submission_allowed(result,answers,legacy,allow_candidates=True))

    def test_online_agent_prose_is_not_recorded_as_user_or_model_qualification(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);identity,result,row=self.case(p)
            notes=p/'direct_audio_sections.json';notes.write_text('{}')
            row.update(basis='agent_online_audio_review',automatic_submit_allowed=False,stage='selected',
                       source_notes_sha256=hashlib.sha256(notes.read_bytes()).hexdigest())
            (p/'agent_online_review.json').write_text(json.dumps(row))
            self.assertEqual(generate(p,result,{'overall':'B'}),row['text'])
            saved=json.loads((p/'grounded_comment.json').read_text())
            self.assertEqual(saved['comment_protocol'],'agent-listening-v1')
            self.assertIs(saved['automatic_submit_allowed'],False)
            row['stage']='submitted';(p/'agent_online_review.json').write_text(json.dumps(row))
            self.assertIsNone(listening_review(p,result))
