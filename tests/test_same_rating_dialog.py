import random
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch

import cv2
import numpy as np

from remote_ratings import ReviewPending
from same_rating_dialog import make_reason, read_dialog, handle_dialog,same_question,choose_question
from integrated_app import IntegratedApp
from human_mouse import HumanMouse, Cancelled, english_typing_plan


def localized_fixture(context=None):
    target=(context or {}).get('target_text','The sample has smooth phrasing.')
    return {'state':'supported','target_text':target,'audio_sha256':{'A':'audio-A','B':'audio-B'},
            'observations':[{'kind':'mid_phrase_pause','less_fluent':'A','more_continuous':'B',
                'phrase':' '.join(target.split()[:4]),'pause':{'start':1.2,'end':2.0,'seconds':.8},
                'counterpart_pause_seconds':.1,
                'checks':['independent_word_alignment','punctuation_excluded','silero_vad_gap','low_energy_gap']}]}


class MiloDialogRegressionTests(unittest.TestCase):
    def test_actual_milo_dialog_and_faint_unfocused_outline(self):
        from vision import Detector
        image=cv2.imread(str(Path(__file__).parent/'fixtures/oct30_milo_empty_dialog.png'))
        detector=Detector()
        dialog=read_dialog(detector,image)
        self.assertEqual(dialog['count'],0)
        self.assertIn('every dimension',dialog['question'])
        self.assertFalse(dialog['enabled'])
        x,y,w,h=dialog['field']
        faint=image.copy()
        cv2.rectangle(faint,(x,y),(x+w-1,y+h-1),(255,255,255),6)
        cv2.rectangle(faint,(x,y),(x+w-1,y+h-1),(250,250,250),1)
        recovered=read_dialog(detector,faint)
        self.assertEqual(recovered['count'],0)
        self.assertLess(abs(recovered['field'][0]-x),4)
        self.assertLess(abs(recovered['field'][1]-y),4)


class ReasonTests(unittest.TestCase):
    def test_zoomed_character_hint_cannot_replace_complete_question(self):
        question='Why does one output clearly win (or tie) on every dimension? (min 20 characters)'
        self.assertEqual(choose_question(question,'20 characters)'),question)
        self.assertEqual(choose_question('20 characters)',question),question)
        with self.assertRaises(ReviewPending):
            choose_question(question,'Which word has unnatural stress?')

    def test_prompt_caret_or_minor_ocr_error_is_not_a_different_question(self):
        question='Why does one output clearly win (or tie) on every dimension? (min 20 characters)'
        self.assertTrue(same_question(question,question.replace('clearly','clear1y')))
        self.assertTrue(same_question(question,'|'+question))
        self.assertFalse(same_question(question,question.replace('20','30')))
        self.assertFalse(same_question(question,question.replace('clearly win','not win')))
        self.assertFalse(same_question(question,'Which word has unnatural stress?'))

    def judgments(self):
        return {'naturalness':{'judgment':'B','evidence':{'A':3.2,'B':3.8}},
                'overall':{'judgment':'B'}}

    question='Why does one output clearly win (or tie) on every dimension? (min 20 characters)'

    def reason(self,judgments=None,choices=None,question=None,context=None):
        return make_reason(judgments if judgments is not None else self.judgments(),
                           choices if choices is not None else dict(naturalness='B',overall='B'),
                           question=self.question if question is None else question,context=context or {'target_text':'The sample has smooth phrasing.'},
                           localized=localized_fixture(context))

    def test_question_and_current_passage_determine_reason_not_randomness(self):
        text=self.reason(context={'target_text':'Best trip ever! Amazing people and culture!'})
        self.assertNotIn('Best trip ever!',text)
        self.assertNotIn('0.80s',text)
        self.assertIn('B',text)
        self.assertIn('B flows better',text)
        self.assertLessEqual(len(text),60)
        self.assertEqual(text,self.reason(context={'target_text':'Best trip ever! Amazing people and culture!'}))
        self.assertIn('B flows better',self.reason(context={'target_text':'What about Mosaic certification?'}))
        self.assertNotIn('excitement',text)
        self.assertNotIn('pronunciation',text)

    def test_missing_or_contradictory_evidence_never_generates_reason(self):
        for judgments,choices in [({},{}),({},dict(naturalness='B',overall=None)),
                                 ({},dict(naturalness='unknown',overall='B'))]:
            with self.assertRaises(ValueError):self.reason(judgments,choices)

    def test_actual_selected_votes_do_not_require_matching_model_scores(self):
        for judgments in ({},self.judgments()):
            text=make_reason(judgments,dict(naturalness='A',overall='A'),question=self.question)
            self.assertIn('A',text)
            self.assertNotIn('B',text)
            self.assertGreaterEqual(len(text),20)
            self.assertNotIn('B',text)
        text=make_reason({},dict(naturalness='A',overall='B'),question=self.question)
        self.assertIn('A for naturalness',text);self.assertIn('B overall',text)

    def test_reason_rephrasings_have_the_same_scope(self):
        for question in ('Please explain your choices.','Add a brief justification.',
                         'What is the reason for these ratings?','Why did you choose this output?',
                         'Please describe your selection.'):
            self.assertTrue(same_question(self.question,question))
            text=make_reason({},dict(naturalness='B',overall='B'),question=question)
            self.assertIn('B',text);self.assertGreaterEqual(len(text),20)
        self.assertTrue(same_question(self.question,self.question.replace('20 characters','20characters')))

    def test_more_dimensions_can_also_get_a_general_reason(self):
        choices={k:'A' for k in ('quality','speaker','pronunciation','naturalness','overall')}
        self.assertIn('A across all ratings',make_reason({},choices,question=self.question))

    def test_scalar_scores_do_not_generate_or_change_localized_reason(self):
        first=self.reason()
        judgments=self.judgments();judgments['naturalness']['evidence']={'A':5,'B':1}
        self.assertEqual(first,self.reason(judgments))
        for local in (None,{'state':'needs_review'}):
            text=make_reason(self.judgments(),dict(naturalness='B',overall='B'),question=self.question,localized=local)
            self.assertIn('B',text)
            self.assertNotIn('mid-phrase',text)
            self.assertNotIn('0.80s',text)

    def test_general_fallback_does_not_claim_words_stress_or_pronunciation(self):
        for reason in ('word_alignment_or_target_mismatch','no_clear_localized_difference'):
            text=make_reason(self.judgments(),dict(naturalness='B',overall='B'),question=self.question,
                             localized={'state':'needs_review','reason':reason})
            self.assertIn('B',text)
            self.assertFalse(any(word in text.lower() for word in ('stress','pronunciation','pause','syllable')))
        text=make_reason(self.judgments(),dict(naturalness='B',overall='B'),question='Which phrase has an unnatural pause?')
        self.assertIn('cannot name a specific word',text)

    def test_different_questions_get_different_scope(self):
        natural=self.reason(question='Explain the naturalness difference between A and B.')
        overall=self.reason(question='Why do you prefer this response overall?')
        self.assertIn('B flows better',natural)
        self.assertNotIn('overall preference',natural)
        self.assertIn('prefer B for smoother phrasing',overall)
        for question in ('','Write the transcript here.'):
            with self.subTest(question=question),self.assertRaises(ValueError):
                self.reason(question=question)
        text=make_reason({},dict(naturalness='A',overall='A'),question='Which word has unnatural stress?')
        self.assertIn('cannot name a specific word',text)

    def test_other_dominant_factor_does_not_invent_specific_pronunciation_claims(self):
        judgments=self.judgments();judgments['overall']['dominant_factor']='pronunciation'
        self.assertNotIn('pronunciation',self.reason(judgments))


class DialogTransactionTests(ReasonTests):
    def flow(self):
        record=SimpleNamespace(data={'model':{'judgments':self.judgments()}})
        record.update=lambda **kwargs:record.data.update(kwargs)
        return SimpleNamespace(comparison_record=record,auto_submit=True,
            submitted_screen={'rows':[{'key':k,'selected':'Response B'} for k in ('naturalness','overall')]},
            detector=Mock(),grab=Mock(return_value=(np.zeros((800,1200,3),np.uint8),None)),
            mouse=Mock(),status=Mock(),log=Mock(),hwnd=1,
            transcript_context={'target_text':'The sample has smooth phrasing.'})

    def exercise(self,flow,initial_count=0,typed_ok=True,question=None,local_result=None):
        calls=[]
        def reading(*args):
            saved=flow.comparison_record.data.get('same_rating_justification',{})
            text=saved.get('text','')
            filled=saved.get('state') in ('typing','filled_verified','confirm_sent')
            return {'box':(300,200,600,400),'field':(325,350,550,90),'confirm':(700,530,150,20),
                    'count':len(text) if filled and typed_ok else initial_count,
                    'text':text if filled and typed_ok else 'manual text' if initial_count else '',
                    'enabled':filled and typed_ok,'question':(self.question if question is None else question) if not filled else '',
                    'instruction':'Please explain why one output wins on every dimension.','minimum':20}
        def click(box,shape,before_press):
            before_press();calls.append(box)
        flow.mouse.click_box.side_effect=click
        with patch('same_rating_dialog.read_dialog',side_effect=reading),patch('fault_guard.read',return_value={}), \
                patch('audio_lab.durable_io.write_json'), \
                patch('localized_justification.load_localized_evidence',return_value=localized_fixture(flow.transcript_context) if local_result is None else local_result):
            handle_dialog(flow,flow.grab()[0])
        return calls

    def test_type_readback_review_then_one_confirm(self):
        flow=self.flow();calls=self.exercise(flow)
        self.assertEqual(len(calls),2)
        flow.mouse.type_ascii.assert_called_once()
        saved=flow.comparison_record.data['same_rating_justification']
        self.assertEqual(saved['state'],'confirm_sent')
        self.assertFalse(saved['word_level_evidence'])
        delays=[c.args[0] for c in flow.mouse.wait_observation.call_args_list]
        self.assertTrue(any(3<=delay<=5 for delay in delays))
        with self.assertRaises(ReviewPending):self.exercise(flow)
        self.assertEqual(flow.mouse.type_ascii.call_count,1)

    def test_missing_localized_difference_fills_short_preference_and_confirms(self):
        for reason in ('word_alignment_or_target_mismatch','no_clear_localized_difference'):
            flow=self.flow()
            calls=self.exercise(flow,local_result={'state':'needs_review','reason':reason,
                'observations':[],'audio_sha256':{}})
            saved=flow.comparison_record.data['same_rating_justification']
            self.assertEqual(saved['state'],'confirm_sent')
            self.assertEqual(saved['basis'],'general_preference')
            self.assertTrue(20<=len(saved['text'])<=90)
            self.assertFalse(saved['phrase_level_evidence'])
            self.assertEqual(len(calls),2)
            flow.mouse.type_ascii.assert_called_once()

    def test_empty_saved_plan_adapts_to_rephrased_prompt_and_selected_votes(self):
        flow=self.flow()
        flow.comparison_record.data['same_rating_justification']={
            'state':'planned','text':'An obsolete draft for A.',
            'choices':dict(naturalness='A',overall='A'),'basis':'whole_clip_naturalness',
            'question':'Explain the naturalness difference.'}
        calls=self.exercise(flow,question='Please describe your selection.')
        self.assertEqual(len(calls),2)
        saved=flow.comparison_record.data['same_rating_justification']
        self.assertEqual(saved['question'],'Please describe your selection.')
        self.assertEqual(saved['choices'],dict(naturalness='B',overall='B'))
        self.assertEqual(saved['state'],'confirm_sent')
        self.assertIn('B',saved['text'])

    def test_reads_and_saves_current_question_and_current_passage(self):
        texts=[]
        for target in ('Best trip ever! Amazing people and culture!', 'What about Mosaic certification?'):
            flow=self.flow();flow.transcript_context={'target_text':target,'instructions':'Adjust speaking manner to the transcript.'}
            self.exercise(flow)
            saved=flow.comparison_record.data['same_rating_justification']
            self.assertEqual(saved['question'],self.question)
            self.assertEqual(saved['request_kind'],'all_dimensions')
            self.assertEqual(saved['target_text'],target)
            self.assertEqual(saved['text'],'In that phrase, B flows better.')
            texts.append(saved['text'])
        self.assertTrue(all(20<=len(text)<=240 for text in texts))

    def test_unrecognized_question_never_types_or_confirms(self):
        flow=self.flow()
        with self.assertRaises(ReviewPending):self.exercise(flow,question='Write the transcript here.')
        flow.mouse.click_box.assert_not_called()
        flow.mouse.type_ascii.assert_not_called()

    def test_question_changed_before_typing_is_not_answered_with_stale_reason(self):
        flow=self.flow()
        dialog={'box':(300,200,600,400),'field':(325,350,550,90),'confirm':(700,530,150,20),
                'count':0,'text':'','enabled':False,'question':self.question,'minimum':20}
        changed={**dialog,'question':'Which word has unnatural stress?'}
        with patch('same_rating_dialog.read_dialog',side_effect=[dialog,changed]), \
                patch('localized_justification.load_localized_evidence',return_value=localized_fixture(flow.transcript_context)),self.assertRaises(ReviewPending):
            handle_dialog(flow,flow.grab()[0])
        flow.mouse.click_box.assert_not_called()
        flow.mouse.type_ascii.assert_not_called()

    def test_existing_manual_text_is_never_replaced(self):
        flow=self.flow()
        with self.assertRaises(ReviewPending):self.exercise(flow,initial_count=25)
        flow.mouse.click_box.assert_not_called();flow.mouse.type_ascii.assert_not_called()

    def test_saved_pending_two_row_submission_resumes_with_localized_reason(self):
        flow=self.flow();flow.submitted_screen={}
        flow.comparison_record.data.update(
            submission_observation={'result':'pending'},
            form_schema={'required_keys':['naturalness','overall']},
            remote_ratings={key:{'judgment':'B'} for key in ('naturalness','overall')})
        flow.comparison_record.data['model']['judgments']['naturalness']['evidence']['B']=3.203
        self.assertEqual(len(self.exercise(flow)),2)
        saved=flow.comparison_record.data['same_rating_justification']
        self.assertEqual(saved['state'],'confirm_sent')
        self.assertNotIn('0.80s',saved['text'])
        self.assertIn('B flows better',saved['text'])

    def test_partial_remote_input_never_confirms_or_retypes(self):
        flow=self.flow()
        with self.assertRaises(ReviewPending):self.exercise(flow,typed_ok=False)
        self.assertEqual(flow.mouse.click_box.call_count,1)
        with self.assertRaises(ReviewPending):self.exercise(flow,initial_count=10,typed_ok=False)
        self.assertEqual(flow.mouse.type_ascii.call_count,1)

    def test_saved_filled_localized_reason_resumes_without_retyping(self):
        flow=self.flow();local=localized_fixture(flow.transcript_context)
        flow.comparison_record.data['same_rating_justification']={
            'state':'filled_verified','text':self.reason(),'basis':'localized_phrase_flow',
            'audio_sha256':local['audio_sha256'],'question':self.question,
            'choices':dict(naturalness='B',overall='B')}
        self.assertEqual(self.exercise(flow),[(700,530,150,20)])
        flow.mouse.type_ascii.assert_not_called()
        self.assertEqual(flow.comparison_record.data['same_rating_justification']['state'],'confirm_sent')

    def test_old_score_only_reason_is_not_automatically_confirmed(self):
        flow=self.flow()
        flow.comparison_record.data['same_rating_justification']={
            'state':'filled_verified','text':'B has the edge in overall naturalness.',
            'choices':dict(naturalness='B',overall='B')}
        with self.assertRaises(ReviewPending):self.exercise(flow)
        flow.mouse.type_ascii.assert_not_called();flow.mouse.click_box.assert_not_called()


class ScreenshotDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vision import Detector
        cls.detector=Detector()

    def test_user_screenshot_locates_empty_textarea_and_disabled_confirmation(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/same_rating_dialog.png'))
        self.assertIsNotNone(image)
        found=read_dialog(self.detector,image)
        self.assertIsNotNone(found)
        self.assertEqual(found['count'],0)
        self.assertFalse(found['enabled'])
        x,y,w,h=found['field']
        self.assertTrue(800<x<830 and 480<y<510 and 500<w<540 and 80<h<110)

    def test_oct30_reads_actual_question_inside_empty_field(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/oct30_question_placeholder.png'))
        found=read_dialog(self.detector,image)
        self.assertEqual(found['count'],0)
        self.assertEqual(found['text'],'')
        self.assertIn('Why does one output clearly win (or tie) on every dimension?',found['question'])
        self.assertEqual(found['minimum'],20)
        self.assertFalse(found['enabled'])

    def test_latest_user_prompt_generates_selected_a_reason_without_audio_models(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/oct30_general_reason_prompt.png'))
        found=read_dialog(self.detector,image)
        self.assertIsNotNone(found)
        self.assertEqual(found['count'],0)
        text=make_reason({},dict(naturalness='A',overall='A'),question=found['question'])
        self.assertIn('A',text)
        self.assertTrue(20<=len(text)<=90)
        self.assertNotEqual(text,'I prefer A for naturalness.')
        self.assertGreaterEqual(len(text),found['minimum'])

    def test_screenshot_readback_and_enabled_button_after_english_input(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/same_rating_dialog.png'))
        text='B is my preference for overall naturalness.'
        # Simulate remote textarea rendering inside the supplied layout.
        cv2.rectangle(image,(818,492),(1334,577),(255,255,255),-1)
        cv2.putText(image,text,(831,519),cv2.FONT_HERSHEY_SIMPLEX,.5,(30,30,30),1,cv2.LINE_AA)
        cv2.rectangle(image,(1225,594),(1343,620),(255,255,255),-1)
        cv2.putText(image,f'{len(text)}/20 characters',(1228,612),cv2.FONT_HERSHEY_SIMPLEX,.43,(100,100,100),1,cv2.LINE_AA)
        cv2.rectangle(image,(1168,635),(1336,678),(35,35,35),-1)
        cv2.putText(image,'Confirm & Submit',(1180,661),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        found=read_dialog(self.detector,image)
        self.assertIsNotNone(found)
        self.assertEqual(found['count'],len(text))
        self.assertEqual(found['text'],text)
        self.assertTrue(found['enabled'])

    def test_actual_focused_textarea_has_one_field_and_preserves_manual_text(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/oct28_manual_reason_dialog.png'))
        found=read_dialog(self.detector,image)
        self.assertIsNotNone(found)
        self.assertEqual(found['count'],34)
        self.assertIn('flat',found['text'].lower())
        self.assertTrue(found['enabled'])

    def test_oct30_filled_reason_survives_missing_back_and_footer_ocr(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/oct30_filled_reason_dialog.png'))
        original=self.detector.ocr
        for missing in ({'goback'},{'goback','confirmsubmit','3820characters'}):
            def flaky_ocr(crop,**kwargs):
                lines,timing=original(crop,**kwargs)
                # Model the intermittent whole-dialog read failure; the
                # independent enlarged footer still uses real screenshot OCR.
                if crop.shape[0]>300:
                    from same_rating_dialog import normalized
                    lines=[line for line in lines or [] if normalized(line[1]) not in missing]
                return lines,timing
            with self.subTest(missing=missing):
                detector=SimpleNamespace(ocr=flaky_ocr)
                found=read_dialog(detector,image)
                self.assertIsNotNone(found)
                self.assertEqual(found['text'],'B has the edge in overall naturalness.')
                self.assertEqual(found['count'],38)
                self.assertTrue(found['enabled'])
                x,y,w,h=found['confirm']
                self.assertTrue(1050<x<1080 and 675<y<700)

    def test_unreadable_confirmation_still_does_not_click(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/oct30_filled_reason_dialog.png'))
        original=self.detector.ocr
        def no_confirm(crop,**kwargs):
            from same_rating_dialog import normalized
            lines,timing=original(crop,**kwargs)
            return [line for line in lines or [] if normalized(line[1])!='confirmsubmit'],timing
        with self.assertRaises(ReviewPending):
            read_dialog(SimpleNamespace(ocr=no_confirm),image)

    def test_confirmation_pointer_stays_below_its_verified_label(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/oct30_filled_reason_dialog.png'))
        found=read_dialog(self.detector,image)
        x,y,w,h=found['confirm_press']
        bx,by,bw,bh=found['confirm']
        self.assertGreaterEqual(y,by+bh+3)
        self.assertGreater(np.mean(cv2.cvtColor(image[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)<110),.95)
        point=np.array([round(x+w/2),round(y+h/2)])
        cursor=np.array([[0,0],[0,17],[4,13],[8,22],[11,20],[7,11],[13,11]])+point
        hovered=image.copy()
        cv2.fillPoly(hovered,[cursor],(255,255,255))
        cv2.polylines(hovered,[cursor],True,(0,0,0),1)
        again=read_dialog(self.detector,hovered)
        self.assertEqual(again['text'],found['text'])
        self.assertEqual(again['count'],found['count'])
        self.assertLessEqual(max(abs(a-b) for a,b in zip(again['confirm'],found['confirm'])),3)
        self.assertTrue(again['enabled'])

    def test_oct30_old_filled_screenshot_requires_evidence_review(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/oct30_filled_reason_dialog.png'))
        flow=DialogTransactionTests().flow()
        flow.detector=self.detector
        flow.grab.return_value=(image,None)
        flow.comparison_record.data['same_rating_justification']={
            'state':'filled_verified','text':'B has the edge in overall naturalness.',
            'choices':dict(naturalness='B',overall='B')}
        flow.mouse.click_box.side_effect=lambda box,shape,before_press:before_press()
        with self.assertRaises(ReviewPending):handle_dialog(flow,image)
        flow.mouse.type_ascii.assert_not_called()
        flow.mouse.click_box.assert_not_called()

    def test_localized_multiline_reason_is_read_back_then_confirmed_once(self):
        helper=DialogTransactionTests();flow=helper.flow()
        local=localized_fixture(flow.transcript_context)
        text=helper.reason()
        image=cv2.imread(str(Path(__file__).parent/'fixtures/same_rating_dialog.png'))
        cv2.rectangle(image,(818,492),(1334,577),(255,255,255),-1)
        lines=[];line=''
        for word in text.split():
            candidate=(line+' '+word).strip()
            if cv2.getTextSize(candidate,cv2.FONT_HERSHEY_SIMPLEX,.5,1)[0][0]>490:
                lines.append(line);line=word
            else:line=candidate
        lines.append(line)
        self.assertLessEqual(len(lines),3)
        for index,line in enumerate(lines):
            cv2.putText(image,line,(831,511+index*22),cv2.FONT_HERSHEY_SIMPLEX,.5,(30,30,30),1,cv2.LINE_AA)
        cv2.rectangle(image,(1210,594),(1343,620),(255,255,255),-1)
        cv2.putText(image,f'{len(text)}/20 characters',(1214,612),cv2.FONT_HERSHEY_SIMPLEX,.43,(100,100,100),1,cv2.LINE_AA)
        cv2.rectangle(image,(1168,635),(1336,678),(35,35,35),-1)
        cv2.putText(image,'Confirm & Submit',(1180,661),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        flow.detector=self.detector;flow.grab.return_value=(image,None)
        flow.comparison_record.data['same_rating_justification']={
            'state':'filled_verified','text':text,'basis':'localized_phrase_flow','question':helper.question,
            'audio_sha256':local['audio_sha256'],'choices':dict(naturalness='B',overall='B')}
        flow.mouse.click_box.side_effect=lambda box,shape,before_press:before_press()
        with patch('localized_justification.load_localized_evidence',return_value=local):
            self.assertTrue(handle_dialog(flow,image))
        flow.mouse.type_ascii.assert_not_called();flow.mouse.click_box.assert_called_once()


class PauseRestartTests(unittest.TestCase):
    def app(self):
        app=object.__new__(IntegratedApp)
        app.task_future=Mock();app.task_future.done.return_value=True
        app.audio_workflow=SimpleNamespace(finished=threading.Event(),round_captured=True,
            analysis_done=threading.Event(),analysis_started_at=None)
        return app

    def test_completed_cancelled_worker_does_not_leave_start_blocked_by_old_flags(self):
        app=self.app()
        self.assertFalse(app.local_work_pending())
        app.task_future.done.return_value=False
        self.assertTrue(app.local_work_pending())
        app.task_future.done.return_value=True
        app.audio_workflow.analysis_started_at=1
        self.assertTrue(app.local_work_pending())
        app.audio_workflow.analysis_done.set()
        self.assertFalse(app.local_work_pending())

    def test_guard_refresh_continues_explicit_start_only_after_fresh_ready(self):
        app=self.app();app.status=Mock();app.root=Mock();app.generation=1
        app.confirmed_start=Mock()
        callbacks=[];app.root.after.side_effect=lambda ms,cb:callbacks.append(cb)
        with patch('integrated_app.threading.Thread') as thread, \
                patch('fault_guard.restart_idle_guard',return_value='updated') as refresh, \
                patch('fault_guard.guard_compatibility',return_value=(True,'ready')):
            thread.side_effect=lambda target,daemon:SimpleNamespace(start=target)
            app.refresh_guard_for_start()
            callbacks.pop(0)()
        refresh.assert_called_once();app.confirmed_start.assert_called_once()

    def test_pause_during_guard_refresh_cancels_deferred_start(self):
        app=self.app();app.status=Mock();app.root=Mock();app.generation=1
        app.confirmed_start=Mock()
        callbacks=[];app.root.after.side_effect=lambda ms,cb:callbacks.append(cb)
        with patch('integrated_app.threading.Thread') as thread, \
                patch('fault_guard.restart_idle_guard',return_value='updated'):
            thread.side_effect=lambda target,daemon:SimpleNamespace(start=target)
            app.refresh_guard_for_start();app.generation+=1
            callbacks.pop(0)()
        app.confirmed_start.assert_not_called()


class EnglishKeyboardTests(unittest.TestCase):
    def mouse(self):
        mouse=object.__new__(HumanMouse)
        mouse.gaze_lock=threading.RLock();mouse.event=threading.Event()
        mouse.check_context=Mock();mouse.check_observation=Mock(return_value=False)
        mouse.rng=random.Random(1)
        return mouse

    def test_keyboard_emits_only_bounded_printable_text_and_releases_keys(self):
        mouse=self.mouse();mouse.event=Mock()
        mouse.event.wait.return_value=False
        with patch('human_mouse.u') as api:
            api.GetAsyncKeyState.return_value=0;api.GetKeyState.return_value=0
            api.VkKeyScanW.side_effect=lambda char:ord(chr(char).upper())|(0x100 if chr(char).isupper() else 0)
            text='B is preferred for naturalness.'
            mouse.type_ascii(text)
            downs=[c for c in api.keybd_event.call_args_list if c.args[2]==0]
            ups=[c for c in api.keybd_event.call_args_list if c.args[2]==2]
            self.assertEqual(len(downs),len(ups))
            self.assertEqual(len(downs),len(text)+1)
            with self.assertRaises(ValueError):mouse.type_ascii('short')
            with self.assertRaises(ValueError):mouse.type_ascii('B is preferred.\nPlease submit now.')
            long_text='B has a higher full-clip naturalness estimate than A; this supports both naturalness and overall preference.'
            self.assertGreater(len(long_text),80)
            mouse.type_ascii(long_text)
            with self.assertRaises(ValueError):mouse.type_ascii('B'*241)

    def test_manual_interference_prevents_typing(self):
        mouse=self.mouse();mouse.check_observation.return_value=True
        with patch('human_mouse.u') as api,self.assertRaises(Cancelled):
            mouse.type_ascii('B is preferred for naturalness.')
        api.keybd_event.assert_not_called()

    def test_word_pacing_is_slower_and_punctuation_has_a_pause(self):
        text='B sounds more natural; A is comparatively flat.'
        lead,plan=english_typing_plan(text,random.Random(3))
        duration=lead+sum(hold+after for hold,after in plan)
        self.assertTrue(18<duration<28)
        letters=[after for char,(_,after) in zip(text,plan) if char.isalpha()]
        pauses=[after for char,(_,after) in zip(text,plan) if char in ';.']
        self.assertGreater(min(pauses),max(letters))
        self.assertGreater(len({round(v,3) for v in letters}),5)

    def test_stop_during_key_hold_always_releases_the_key(self):
        mouse=self.mouse();mouse.event=Mock()
        mouse.event.wait.side_effect=lambda seconds:len(api.keybd_event.call_args_list)>0
        with patch('human_mouse.u') as api:
            api.GetAsyncKeyState.return_value=0;api.GetKeyState.return_value=0
            api.VkKeyScanW.return_value=0x42
            with self.assertRaises(Cancelled):mouse.type_ascii('B is preferred for naturalness.')
            self.assertEqual(api.keybd_event.call_args_list[-1].args[2],2)
