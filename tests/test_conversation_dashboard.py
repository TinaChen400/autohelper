import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from compact_ui import show_conversation_phase,show_conversation_result,reset_conversation_result,CONVERSATION_ROWS


class ConversationDashboardTests(unittest.TestCase):
    def test_conflicting_preference_is_not_presented_as_missing_rationale(self):
        app=SimpleNamespace(conversation_sequence=2,question_stage=Mock(),model_duration=Mock(),rationale_preview=Mock())
        show_conversation_phase(app,'await_preference_review')
        self.assertIn('偏好或理由未通过核验',app.question_stage.set.call_args.args[0])
        self.assertNotIn('补全本题理由',app.question_stage.set.call_args.args[0])
        self.assertIn('复核选项与理由',app.rationale_preview.set.call_args.args[0])

    def test_second_question_keeps_ordinal_through_analysis_and_submission(self):
        app=SimpleNamespace(conversation_sequence=2,question_stage=Mock(),model_duration=Mock())
        show_conversation_phase(app,'analysis')
        app.question_stage.set.assert_called_with('连续第 2 题 · 本机分析')
        app.model_duration.set.assert_called_with('正在启动')
        show_conversation_phase(app,'locate_form')
        app.model_duration.set.assert_called_with('分析完成')
        show_conversation_phase(app,'submit')
        app.question_stage.set.assert_called_with('连续第 2 题 · 提交并确认结果')

    def test_reference_uncertainty_does_not_look_like_five_ready_recommendations(self):
        app=SimpleNamespace(conversation_table=Mock(),result_context=Mock(),human_status=Mock(),
            conversation_summary=Mock(),top_result=Mock(),status=Mock())
        show_conversation_result(app,{'variant':'reference_persona',
            'judgments':{'speaker':{'judgment':'Unknown'}},'manual_submit_required':True})
        self.assertTrue(all(c.kwargs['values'][1]=='本题不适用'
                            for c in app.conversation_table.item.call_args_list))
        self.assertIn('尚未自动选',app.status.set.call_args.args[0])
        self.assertIn('Persona Likeness',app.top_result.set.call_args.args[0])

    def test_new_question_clears_previous_choices_report_and_timing(self):
        fields=('top_result','conversation_summary','model_duration','question_duration','result_context','human_status')
        app=SimpleNamespace(**{key:Mock() for key in fields},conversation_table=Mock())
        reset_conversation_result(app)
        app.model_duration.set.assert_called_once_with('—')
        app.question_duration.set.assert_called_once_with('—')
        self.assertEqual(app.conversation_table.item.call_count,len(CONVERSATION_ROWS))
        self.assertTrue(all(c.kwargs['values'][1]=='待生成' for c in app.conversation_table.item.call_args_list))

    def test_five_actual_model_fields_and_uncertainty_are_shown(self):
        app=SimpleNamespace(conversation_table=Mock(),result_context=Mock(),human_status=Mock(),conversation_summary=Mock(),top_result=Mock())
        answers={'responsiveness':'B','naturalness':'B','overall':'Unknown','human_a':'AI','human_b':'真人'}
        show_conversation_result(app,{'judgments':{k:{'judgment':v} for k,v in answers.items()},'report':'local.json'})
        shown={call.args[0]:call.kwargs['values'][1] for call in app.conversation_table.item.call_args_list}
        self.assertEqual(set(shown),{key for key,_ in CONVERSATION_ROWS})
        self.assertEqual(shown['human_a'],'AI');self.assertEqual(shown['human_b'],'真人')
        self.assertIn('待你确认',shown['overall'])
        app.result_context.set.assert_called_once_with('本机听评报告：local.json')
        self.assertIn('待复核',app.conversation_summary.set.call_args.args[0])
        self.assertIn('自然度 B',app.top_result.set.call_args.args[0])
        self.assertIn('待复核',app.top_result.set.call_args.args[0])
