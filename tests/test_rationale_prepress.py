"""No native input: drive the real rationale transaction with virtual hover."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import unittest
import cv2
import numpy as np
from tests.test_same_rating_dialog import DialogTransactionTests,localized_fixture
from same_rating_dialog import handle_dialog
from remote_ratings import ReviewPending

class RationalePrepressTests(unittest.TestCase):
    def exercise(self,change=None,hover=False):
        helper=DialogTransactionTests();flow=helper.flow();pointer=[None];reads=[0]
        from question_progress import QuestionProgress
        flow.question_progress=QuestionProgress(flow.comparison_record)
        flow.question_progress.submitted('assistant','initial_submit')
        base={'box':(300,200,600,400),'field':(325,350,550,90),
              'field_press':(360,416,120,8),'confirm':(700,530,150,20),
              'confirm_body':(690,520,170,42),'count':0,'text':'',
              'enabled':False,'question':helper.question,'minimum':20}
        def read(*args):
            reads[0]+=1;r=deepcopy(base)
            saved=flow.comparison_record.data.get('same_rating_justification',{})
            if saved.get('state') in ('typing','filled_verified','confirm_sent'):
                r.update(count=len(saved['text']),text=saved['text'],enabled=True,question='')
            elif pointer[0] is not None:
                if hover and pointer[0][1]<410:r['question']='20 characters'
                if change:change(r)
            return r
        def click(box,shape,before_press):
            pointer[0]=(box[0]+box[2]/2,box[1]+box[3]/2)
            before_press()
        flow.mouse.click_box.side_effect=click
        flow.prepress_error=None
        with patch('same_rating_dialog.read_dialog',side_effect=read),\
             patch('localized_justification.load_localized_evidence',return_value=localized_fixture(flow.transcript_context)):
            try:handle_dialog(flow,flow.grab()[0])
            except ReviewPending as exc:flow.prepress_error=str(exc)
        return flow

    def test_text_label_jitter_does_not_move_the_actual_confirmation_button(self):
        flow=self.exercise(change=lambda r:r.update(confirm=(705,530,145,20)))
        self.assertIsNone(flow.prepress_error)
        flow.mouse.type_ascii.assert_called_once()
        self.assertEqual(flow.comparison_record.data['same_rating_justification']['state'],'confirm_sent')
        progress=flow.comparison_record.data['question_progress']
        self.assertEqual(progress['label'],'等待理由确认结果')
        self.assertEqual(progress['submit_attempt'],1)

    def test_pointer_does_not_cover_placeholder_during_the_prepress_read(self):
        flow=self.exercise(hover=True)
        self.assertIsNone(flow.prepress_error)
        flow.mouse.type_ascii.assert_called_once()

    def test_real_changes_still_block_before_typing_and_identify_the_check(self):
        changes={'count':lambda r:r.update(count=7,text='my text'),
                 'minimum':lambda r:r.update(minimum=30),
                 'question':lambda r:r.update(question='Which word has unnatural stress?'),
                 'field':lambda r:r.update(field=(325,390,550,90)),
                 'confirm':lambda r:r.update(confirm_body=(730,520,170,42))}
        for key,change in changes.items():
            with self.subTest(key=key):
                flow=self.exercise(change=change)
                self.assertIsNotNone(flow.prepress_error)
                flow.mouse.type_ascii.assert_not_called()
                status=flow.comparison_record.data['same_rating_input_status']
                self.assertEqual(status['stage'],'before_field')
                self.assertIn(key,status['differences'])
                self.assertEqual(flow.comparison_record.data['question_progress']['label'],'理由输入前复核未通过')

    def test_real_saved_modal_provides_a_blank_cursor_halo_and_stable_control(self):
        from vision import Detector
        from same_rating_dialog import read_dialog,same_dialog
        image=cv2.imread(str(Path(__file__).parent/'fixtures/oct30_question_placeholder.png'))
        detector=Detector();before=read_dialog(detector,image)
        self.assertIsNotNone(before['confirm_body'])
        x,y,w,h=before['field_press']
        hovered=image.copy();px,py=round(x+w/2),round(y+h/2)
        cv2.line(hovered,(px,py-9),(px,py+8),(20,20,20),1)
        cv2.line(hovered,(px-3,py-9),(px+3,py-9),(20,20,20),1)
        cv2.line(hovered,(px-3,py+8),(px+3,py+8),(20,20,20),1)
        after=read_dialog(detector,hovered)
        self.assertTrue(same_dialog(before,after))
        self.assertEqual(after['count'],0)
        self.assertEqual(before['minimum'],after['minimum'])
        arrow=np.array([[0,0],[0,17],[4,13],[8,22],[11,20],[7,11],[13,11]])+[px,py]
        fx,fy,fw,fh=before['field']
        self.assertLess(int(arrow[:,1].max()),fy+fh-2)
        hovered=image.copy();cv2.fillPoly(hovered,[arrow],(255,255,255))
        cv2.polylines(hovered,[arrow],True,(0,0,0),1)
        after=read_dialog(detector,hovered)
        self.assertTrue(same_dialog(before,after))
        self.assertLessEqual(max(abs(a-b) for a,b in zip(before['field'],after['field'])),2)

    def test_repeated_prepress_failures_stop_instead_of_resetting_wait_forever(self):
        from integrated_app import RecordedWorkflow
        from remote_ratings import JustificationBlocked
        from unittest.mock import Mock
        helper=DialogTransactionTests();source=helper.flow()
        flow=RecordedWorkflow.__new__(RecordedWorkflow)
        flow.mouse=source.mouse;flow.grab=source.grab;flow.hwnd=1
        flow.status=Mock();flow.log=Mock();flow.comparison_record=source.comparison_record
        with patch('same_rating_dialog.handle_dialog',side_effect=ReviewPending('before_field: question')) as read:
            with self.assertRaises(JustificationBlocked):flow.wait_for_next_question()
        self.assertEqual(read.call_count,3)
        self.assertEqual(flow.comparison_record.data['justification_review_status']['attempt'],3)
        flow.mouse.click_box.assert_not_called()

    def test_saved_empty_dialog_variants_have_an_entry_away_from_the_text(self):
        from vision import Detector
        from same_rating_dialog import read_dialog
        detector=Detector()
        for name in ('same_rating_dialog.png','oct30_question_placeholder.png',
                     'oct30_general_reason_prompt.png','oct30_milo_empty_dialog.png',
                     'nov15_same_rating_dialog.png'):
            with self.subTest(fixture=name):
                image=cv2.imread(str(Path(__file__).parent/'fixtures'/name))
                dialog=read_dialog(detector,image)
                self.assertEqual(dialog['count'],0)
                self.assertIsNotNone(dialog['field_press'])
                x,y,w,h=dialog['field_press'];fx,fy,fw,fh=dialog['field']
                self.assertTrue(fx<x<x+w<fx+fw and fy<y<y+h<fy+fh)

    def test_runner_does_not_retry_submission_after_rationale_is_blocked(self):
        from tests.test_continuous_runner import ContinuousRunnerTests
        from remote_ratings import JustificationBlocked
        helper=ContinuousRunnerTests();flow=helper.flow();runner=helper.runner(flow)
        flow.remote_submitted=True
        flow.wait_for_next_question.side_effect=JustificationBlocked('before_field: field')
        runner.run()
        self.assertTrue(runner.event.is_set())
        flow.wait_for_next_question.assert_called_once()
        flow.recover_current_question.assert_not_called()
        self.assertTrue(flow.pending_review)

if __name__=='__main__':unittest.main()
