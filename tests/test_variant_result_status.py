import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from compact_ui import show_conversation_result

class VariantStatusTests(unittest.TestCase):
    def test_four_item_question_does_not_show_missing_responsiveness(self):
        app=self.app();app.conversation_agent_assisted_submit=True
        show_conversation_result(app,{'judgments':{'responsiveness':{'judgment':'Unknown'}},
            'required_keys':['naturalness','overall','human_a','human_b']})
        row=next(call for call in app.conversation_table.item.call_args_list if call.args[0]=='responsiveness')
        self.assertEqual(row.kwargs['values'][1],'本题不要求')

    def test_agent_assisted_mode_does_not_request_human_confirmation(self):
        app=self.app();app.conversation_agent_assisted_submit=True
        show_conversation_result(app,{'judgments':{'overall':{'judgment':'Unknown'}},
            'manual_submit_required':True,'required_keys':['overall'],'answers_present':[]})
        message=app.status.set.call_args.args[0]
        self.assertIn('自动',message)
        self.assertNotIn('请',message);self.assertNotIn('由你',message)

    def test_automatically_routed_audio_notes_show_actual_filled_status(self):
        app=self.app();app.conversation_workflow=SimpleNamespace(direct_audio_review=True)
        show_conversation_result(app,{'judgments':{'overall':{'judgment':'B'}},
            'manual_submit_required':True,'required_keys':['overall'],'answers_present':['overall'],
            'rationale_verified':True})
        message=app.status.set.call_args.args[0]
        self.assertIn('已填写并读回',message)
        self.assertNotIn('请你',message)

    def app(self):
        return SimpleNamespace(conversation_table=Mock(),result_context=Mock(),human_status=Mock(),status=Mock(),root=Mock())

    def test_unresolved_single_overall_does_not_claim_ready(self):
        app=self.app()
        show_conversation_result(app,{'judgments':{'overall':{'judgment':'Unknown'}},
            'manual_submit_required':True,'required_keys':['overall'],'answers_present':[]})
        self.assertIn('尚未可靠判定',app.status.set.call_args.args[0])
        self.assertNotIn('推荐已准备好',app.status.set.call_args.args[0])
        self.assertTrue(any(c.kwargs['values'][1]=='本题不要求' for c in app.conversation_table.item.call_args_list))

    def test_legacy_variant_retains_its_review_status(self):
        app=self.app();show_conversation_result(app,{'judgments':{},'manual_submit_required':True})
        self.assertIn('推荐已准备好',app.status.set.call_args.args[0])
        self.assertFalse(any(c.kwargs['values'][1]=='本题不要求' for c in app.conversation_table.item.call_args_list))
