import json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from copy import deepcopy
from v2_reason_style import normalize
from v2_single_comparison import validate,evaluate,load

CASE=Path(__file__).parent/'fixtures/dec06_v2_wording_block/case.json'

class WordingBlockTests(unittest.TestCase):
    def setUp(self):self.case=json.loads(CASE.read_text(encoding='utf-8'))

    def test_actual_original_reason_is_locally_fixed_without_another_model(self):
        from v2_rationale_repair import repair
        call=Mock();original=self.case['candidate']
        with tempfile.TemporaryDirectory() as tmp:
            row=repair(tmp,original,self.case['packet'],self.case['audio_sha256'],call,validate,'fixed')
        call.assert_not_called();self.assertEqual(row['choice'],'B')
        for key in ('choice','evidence','comparison','uncertainty'):self.assertEqual(row[key],original[key])
        self.assertNotIn('engaging',row['text']);self.assertIn('rhythm',row['text']);self.assertIn('stress',row['text'])
        self.assertEqual(normalize(row['text'],'B'),row['text'])

    def test_actual_failed_rewrite_keeps_quote_and_traits(self):
        row=deepcopy(self.case['candidate'])
        row['text']=json.loads(self.case['rewrite']['response']['message']['content'])['text']
        row=validate(row,self.case['packet'],self.case['audio_sha256'])
        self.assertIn('ripped left pocket',row['text']);self.assertIn('smoother',row['text'])
        self.assertNotIn('consistent',row['text']);self.assertNotIn('engaging',row['text'])

    def test_negation_and_sole_generic_claim_are_not_deleted_to_fake_validity(self):
        for text in ('B is not engaging.','B is engaging.','B is less engaging than A.'):
            self.assertEqual(normalize(text,'B'),text)

    def test_tie_context_wording_is_advisory_under_relaxed_policy(self):
        row=deepcopy(self.case['candidate']);row['choice']='Both Good'
        row['text']='Both versions sound soothing with enthusiastic pauses and a smooth rhythm.'
        self.assertEqual(validate(row,self.case['packet'],self.case['audio_sha256'])['choice'],'Both Good')

    def test_style_only_words_do_not_block_ready_or_trigger_extra_rewrite(self):
        from tests.test_v2_single_comparison import SingleComparisonTests
        harness=SingleComparisonTests();harness.setUp()
        try:
            harness.candidate.update(choice='B',text='B is engaging and consistent, which makes the whole recording effective.')
            with tempfile.TemporaryDirectory() as tmp:
                with patch('v2_single_comparison.sources',return_value=harness.sources):
                    row=evaluate(tmp,harness.result,call=harness.call)
                    self.assertEqual(row['state'],'ready');self.assertEqual(row['choice'],'B')
                    self.assertTrue(row['rationale_style_advisory'])
                    self.assertIsNotNone(load(tmp,{**harness.result,'overall_delivery_review':row}))
                    self.assertEqual(sum(p=='/api/chat' for p,_ in harness.calls),1)
                    from v2_submission import allowed
                    linked={**harness.result,'overall_delivery_review':row,'state':'candidate_ready',
                      'question_identity':row['question_identity'],'audio_sha256':row['audio_sha256'],
                      'delivery_reviewed_overall':'B'}
                    self.assertTrue(allowed(linked,{'overall':'B'},{'overall_only':True,'rows':[{'key':'overall'}]},True))
        finally:harness.tearDown()

    def test_pending_message_does_not_claim_preference_unknown(self):
        from conversation_v2 import ConversationV2
        with tempfile.TemporaryDirectory() as tmp:
            flow=ConversationV2.__new__(ConversationV2);flow.folder=Path(tmp);flow.send=Mock();flow.log=Mock()
            (flow.folder/'overall_delivery_review.json').write_text(json.dumps({'state':'rationale_pending','choice':'B'}))
            flow.status('总体偏好尚无可靠结论：理由措辞未通过')
            statuses=[c.args[1] for c in flow.send.call_args_list if c.args[0]=='status']
            self.assertTrue(any('选择 B' in text and '理由' in text for text in statuses))
            self.assertFalse(any('尚无可靠结论' in text for text in statuses))

    def test_changed_audio_evidence_cannot_be_kept_as_a_valid_locked_choice(self):
        from tests.test_v2_single_comparison import SingleComparisonTests
        harness=SingleComparisonTests();harness.setUp()
        try:
            harness.candidate.update(choice='B',text='B is engaging and consistent, which makes the whole recording effective.')
            changed=(*harness.sources[:2],'changed-notes',*harness.sources[3:])
            with tempfile.TemporaryDirectory() as tmp:
                with patch('v2_single_comparison.sources',side_effect=[harness.sources,changed]):
                    row=evaluate(tmp,harness.result,call=harness.call)
                    self.assertEqual(row['state'],'unresolved');self.assertEqual(row['choice'],'Unknown')
        finally:harness.tearDown()
