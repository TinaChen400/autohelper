"""Written rationale -> shifted footer -> direct submit, with virtual input."""
import threading,unittest,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2
from rating_reader import read_rating_screen,refresh_submit_boxes,submit_enabled
from vision import Detector
from remote_ratings import RatingController

FIXTURE=Path(__file__).parent/'fixtures/dec01_rationale_submit'
class RationaleSubmitIncidentTests(unittest.TestCase):
    def test_actual_counter_reflow_relocates_submit_using_only_local_ocr(self):
        detector=Detector()
        before=cv2.imread(str(FIXTURE/'blank_form.png'));after=cv2.imread(str(FIXTURE/'filled_form.png'))
        screen=read_rating_screen(detector,before)
        self.assertEqual(screen['form_schema']['required_keys'],['overall'])
        self.assertFalse(submit_enabled(after,screen['submit_boxes']))
        with patch.object(detector,'ui_lines',wraps=detector.ui_lines) as local:
            boxes=refresh_submit_boxes(detector,after,screen['submit_boxes'])
        local.assert_called_once()
        crop=local.call_args.args[0]
        self.assertLess(crop.shape[0],after.shape[0]/3)
        self.assertTrue(submit_enabled(after,boxes))
        self.assertNotEqual(boxes,screen['submit_boxes'])
        from tests.test_direct_submit import DirectSubmitTests
        controller,flow,_,_=DirectSubmitTests().case()
        flow.snapshot.return_value=after
        controller.press_submit(after,{**screen,'submit_boxes':boxes,'submit_enabled':True},verify_answers=False)
        flow.mouse.click_box.assert_called_once()
        self.assertTrue(flow.remote_submitted)
        self.assertFalse(submit_enabled(before,refresh_submit_boxes(detector,before,screen['submit_boxes'])))
        with patch.object(detector,'ui_lines',side_effect=AssertionError('already enabled')):
            self.assertEqual(refresh_submit_boxes(detector,after,boxes),boxes)

    def test_completed_reason_submits_without_observer_or_answer_review(self):
        from tests.test_direct_submit import DirectSubmitTests
        controller,flow,image,screen=DirectSubmitTests().case()
        row=screen['rows'][4];row.update(selection_state='selected',selected='Response B')
        schema={'required_keys':['overall'],'factor_keys':[],'rationale_required':True,'basis':'overall_preference_with_rationale'}
        screen.update(rows=[row],form_schema=schema,submit_enabled=False)
        completed={**screen,'submit_enabled':True,'submit_boxes':[(200,220,80,25)]}
        controller.record.data.update(form_schema=schema,model={'judgments':{'overall':{'judgment':'B'}}})
        flow.direct_result_fill=True;flow.auto_submit=True
        flow.analysis_done=threading.Event();flow.analysis_done.set()
        flow.settings=SimpleNamespace(max_scrolls=1);flow.detector=Mock();flow.send=Mock();flow.targets={}
        controller.publish=Mock();controller.store=Mock();controller.apply_row=Mock(return_value=image)
        with patch('remote_ratings.read_rating_screen',return_value=screen),patch('remote_ratings.refresh_selections',return_value=[row]),patch('legacy_rationale.cached_field',return_value={'field':(1,1,10,10)}),patch('legacy_rationale.complete',return_value=(image,completed)),patch.object(controller,'press_submit') as submit,patch('remote_ratings.RemoteRatingObserver',side_effect=AssertionError('no observer before submit')):
            controller.run()
        submit.assert_called_once_with(image,completed,verify_answers=False)
        flow.mouse.scroll.assert_not_called()
