import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from task_modes import route_selected_mode,LEGACY,CONVERSATION,ARENA
from conversation_task_profile import no_reference_start_profile
from audio_lab.overall_delivery_review import concise_rationale

class RuleScopeAuditTests(unittest.TestCase):
    def test_gui_routes_are_isolated(self):
        for mode in (LEGACY,CONVERSATION,ARENA,'unknown'):
            app=SimpleNamespace(task_mode=SimpleNamespace(get=lambda:mode),local_work_pending=lambda:False,status=Mock())
            with patch('conversation_auto.start_conversation') as conversation,patch('arena_native.open_arena') as arena:
                self.assertEqual(route_selected_mode(app),mode!=LEGACY)
                self.assertEqual(conversation.call_count,int(mode==CONVERSATION))
                self.assertEqual(arena.call_count,int(mode==ARENA))

    def test_visible_legacy_fields_do_not_enter_listen_first_shortcut(self):
        header='two versions same conversation Speaker 1 Speaker 2 no transcript judge only what you hear'
        self.assertIsNotNone(no_reference_start_profile([(None,header,1)]))
        for label in ('Conversational Naturalness','Conversational Responsiveness','Human Likeness','Speaker Similarity','Pronunciation Accuracy'):
            self.assertIsNone(no_reference_start_profile([(None,header+' '+label,1)]))

    def test_supported_repeated_rationale_is_advisory_not_a_stop(self):
        text='A sounds doubtful at the question, while B keeps a calm tone.'
        packet={'recordings':{n:{'facts':[{'id':0,'text':t,'source':'direct_audio_note'}]} for n,t in {'A':'A sounds doubtful at the question','B':'B keeps a calm tone'}.items()}}
        with tempfile.TemporaryDirectory() as tmp,patch('conversation_comment_writer.recent_comments',return_value=[text]):
            call=Mock(return_value={'message':{'content':json.dumps({'text':text})}})
            self.assertEqual(concise_rationale(Path(tmp),'A',{n:{'fact_id':0} for n in 'AB'},packet,call),text)
            attempts=json.loads((Path(tmp)/'rationale_wording_attempts.json').read_text())['attempts']
            self.assertTrue(attempts[0]['history_is_advisory'])
            self.assertTrue(attempts[0]['similar_to_recent'])
            self.assertEqual(call.call_count,1)
