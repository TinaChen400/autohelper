import unittest
from unittest.mock import Mock,patch
import numpy as np
from conversation_form import fill_with_recovery


class FillRecoveryTests(unittest.TestCase):
    def test_failed_choice_reuses_bound_result_without_resubmission(self):
        image=np.zeros((100,200,3),np.uint8)
        screen={'rows':[],'submit_boxes':[]}
        mouse=Mock();commit=Mock();notify=Mock()
        with patch('conversation_form.fill_and_submit',side_effect=[
                RuntimeError('选项点击未核验成功，停止提交。'),'filled']) as fill, \
             patch('remote_ratings.same_layout',return_value=True), \
             patch('conversation_form.check_bound'), \
             patch('conversation_form.refresh_selections',return_value=[]), \
             patch('rating_reader.submit_enabled',return_value=False):
            self.assertEqual(fill_with_recovery(None,lambda:image,mouse,(image,screen),
                {'human_a':'真人'},commit,on_recovery=notify),'filled')
        self.assertEqual(fill.call_count,2)
        self.assertIs(fill.call_args_list[0].args[4],fill.call_args_list[1].args[4])
        commit.assert_not_called();notify.assert_called_once()

    def test_submit_attempt_never_retries_even_if_error_looks_retryable(self):
        commit=Mock()
        def submit(*args,**kwargs):
            args[5]()
            raise RuntimeError('选项点击未核验成功，停止提交。')
        with patch('conversation_form.fill_and_submit',side_effect=submit) as fill:
            with self.assertRaises(RuntimeError):
                fill_with_recovery(None,Mock(),Mock(),None,{},commit)
        self.assertEqual(fill.call_count,1);commit.assert_called_once()

    def test_changed_page_is_not_retried(self):
        with patch('conversation_form.fill_and_submit',side_effect=RuntimeError('题目画面已变化')) as fill:
            with self.assertRaises(RuntimeError):fill_with_recovery(None,Mock(),Mock(),None,{},Mock())
        self.assertEqual(fill.call_count,1)
