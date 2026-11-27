"""User-authorized click-dispatch submission; no post-choice vote readback."""
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest
import tempfile
import threading
from pathlib import Path
import numpy as np
from remote_ratings import RatingController

class DirectSubmitTests(unittest.TestCase):
    def case(self):
        image=np.full((300,600,3),255,np.uint8)
        keys=['quality','speaker','pronunciation','naturalness','overall','factor']
        choices=['Both Good','B','Both Good','B','B','naturalness']
        data={'form_schema':{'required_keys':keys},'auto_actions':[]}
        record=SimpleNamespace(data=data,save_remote=Mock())
        record.update=lambda **kw:data.update(kw)
        flow=SimpleNamespace(comparison_record=record,mouse=Mock(),status=Mock(),log=Mock(),
             remote_submitted=False,remote_question_changed=False,snapshot=Mock(return_value=image),
             note_submission=Mock())
        flow.mouse.click_box.side_effect=lambda box,shape,before_press:before_press()
        controller=RatingController(flow)
        controller.expected=dict(zip(keys,choices));controller.attempt_counts={k:1 for k in keys}
        rows=[{'key':k,'label_box':(10,20+i*30,80,15),
               'options':{('Naturalness' if k=='factor' else 'Both Good' if v=='Both Good' else 'Response B'):(180,20+i*30,70,20)},
               'selection_state':'ambiguous','selected':None} for i,(k,v) in enumerate(zip(keys,choices))]
        return controller,flow,image,{'rows':rows,'submit_boxes':[(400,250,90,25)]}

    def test_all_six_clicks_submit_even_when_pronunciation_readback_would_be_ambiguous(self):
        c,flow,image,screen=self.case()
        with patch('remote_ratings.same_layout',return_value=True),\
             patch('remote_ratings.submit_enabled',return_value=True),\
             patch('remote_ratings.refresh_selections',side_effect=AssertionError('No answer reread')),\
             patch('remote_ratings.read_rating_screen',side_effect=AssertionError('No new OCR')),\
             patch.object(c,'recover_rows',side_effect=AssertionError('No recovery')),\
             patch.object(c,'reconcile_preferences',side_effect=AssertionError('No preference recheck')):
            self.assertTrue(c.submit_dispatched_ratings(image,screen))
            self.assertTrue(flow.remote_submitted)
            self.assertTrue(c.submit_dispatched_ratings(image,screen))
        flow.mouse.click_box.assert_called_once()
        flow.note_submission.assert_called_once()
        self.assertEqual(flow.note_submission.call_args.args[-1],'direct_submit_after_click_dispatch')
        self.assertFalse(c.record.data['rating_completion']['selection_readback'])
        self.assertEqual(c.record.data['direct_submission_choices']['pronunciation'],'Both Good')

    def test_unexecuted_plan_or_missing_required_click_is_not_treated_as_sent(self):
        c,flow,image,screen=self.case();c.attempt_counts.pop('pronunciation')
        self.assertFalse(c.submit_dispatched_ratings(image,screen))
        flow.mouse.click_box.assert_not_called()

    def test_persisted_sent_clicks_can_submit_without_rechecking_their_colors(self):
        c,flow,image,screen=self.case();c.attempt_counts={}
        c.record.data['auto_actions']=[{'dimension':k,'judgment':v,'state':'sent_unverified'}
                                       for k,v in c.expected.items()]
        with patch('remote_ratings.same_layout',return_value=True),\
             patch('remote_ratings.submit_enabled',return_value=True),\
             patch('remote_ratings.refresh_selections',side_effect=AssertionError('No answer reread')):
            self.assertTrue(c.submit_dispatched_ratings(image,screen))
        flow.mouse.click_box.assert_called_once()

    def test_normal_rating_run_submits_immediately_after_the_last_row(self):
        c,flow,image,screen=self.case()
        flow.submit_without_rating_recheck=True;flow.auto_submit=True
        flow.analysis_done=threading.Event();flow.analysis_done.set()
        flow.settings=SimpleNamespace(max_scrolls=1);flow.detector=object();flow.send=Mock()
        screen.update(submit_enabled=True,form_schema=c.record.data['form_schema'])
        c.record.data['model']={'judgments':{k:{'judgment':v} for k,v in c.expected.items() if k!='factor'}}
        c.record.data['model']['judgments']['overall']['dominant_factor']='naturalness'
        for row in screen['rows']:row.update(name=row['key'],selection_state='none')
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flow.audio_folder=Path(tmp);flow.directory=Path(tmp)
            with patch('remote_ratings.read_rating_screen',return_value=screen),\
                 patch('remote_ratings.same_layout',return_value=True),\
                 patch('remote_ratings.submit_enabled',return_value=True),\
                 patch('remote_ratings.refresh_selections',side_effect=[screen['rows']]) as refresh,\
                 patch.object(c,'apply_row',return_value=image) as fill,\
                 patch.object(c,'recover_rows',side_effect=AssertionError('No post-fill recovery')),\
                 patch.object(c,'reconcile_preferences',side_effect=AssertionError('No post-fill review')),\
                 patch('remote_ratings.RemoteRatingObserver') as observer:
                c.run()
        self.assertEqual(fill.call_count,6)
        self.assertEqual(refresh.call_count,1)  # Initial form observation only.
        observer.assert_not_called()
        flow.mouse.click_box.assert_called_once()
        self.assertTrue(flow.remote_submitted)

    def test_changed_page_still_prevents_clicking_a_stale_submit_location(self):
        c,flow,image,screen=self.case()
        with patch('remote_ratings.same_layout',return_value=False):
            with self.assertRaises(RuntimeError):c.submit_dispatched_ratings(image,screen)
        flow.mouse.click_box.assert_not_called()

    def test_same_rating_reason_uses_the_dispatched_choices_without_vote_readback(self):
        from tests.test_same_rating_dialog import DialogTransactionTests
        helper=DialogTransactionTests();flow=helper.flow();flow.submitted_screen={'rows':[]}
        flow.comparison_record.data['direct_submission_choices']={
            'naturalness':'B','overall':'B','factor':'naturalness'}
        helper.exercise(flow)
        saved=flow.comparison_record.data['same_rating_justification']
        self.assertEqual(saved['choices'],{'naturalness':'B','overall':'B'})
        self.assertEqual(saved['state'],'confirm_sent')
        flow.mouse.type_ascii.assert_called_once()

if __name__=='__main__':unittest.main()
