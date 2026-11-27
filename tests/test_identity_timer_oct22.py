from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest
import numpy as np
from remote_timer import acquire_timer_focus
from integrated_app import RecordedWorkflow


class RepairTests(unittest.TestCase):
    def test_prompt_label_confusions_keep_identifier_digits_literal(self):
        from rating_reader import question_marker
        for label in ('Prompt','PIompt','Plompt','P1ompt','Pr0mpt'):
            self.assertEqual(dict(question_marker([(None,label+' #13698528 Run #27359',.95)])),
                             {'prompt':'13698528','run':'27359'})
        self.assertEqual(dict(question_marker([(None,'PIompt #13598528 Run #27359',.95)]))['prompt'],'13598528')

    def test_actual_exhibition_first_frame_header_has_literal_consensus(self):
        import cv2
        from vision import Detector
        detector=Detector()
        path=Path(__file__).parent/'fixtures/oct30_exhibition_identity.png'
        marker=detector.read_question_marker(cv2.imread(str(path)),fresh=True)
        self.assertEqual(dict(marker),{'prompt':'13698528','run':'27359'})
        self.assertTrue(detector.last_marker_consensus)

    def focus(self,success=False,busy=False,attach=True):
        now=[0.]; foreground=[2]
        api=SimpleNamespace(GetAsyncKeyState=Mock(return_value=0),GetAncestor=lambda h,n:h,
            GetForegroundWindow=lambda:foreground[0],GetWindowThreadProcessId=Mock(return_value=20),
            AttachThreadInput=Mock(return_value=attach),ShowWindow=Mock())
        api.SetForegroundWindow=Mock(side_effect=lambda h:foreground.__setitem__(0,h) if success else None)
        kernel=SimpleNamespace(GetCurrentThreadId=lambda:10)
        position=(lambda:(now[0],0)) if busy else lambda:(0,0)
        result=acquire_timer_focus(1,api,kernel,position,clock=lambda:now[0],sleep=lambda s:now.__setitem__(0,now[0]+s))
        return result,api

    def test_focus_success_detaches_input_threads(self):
        result,api=self.focus(success=True)
        self.assertTrue(result['ready'])
        self.assertEqual(api.AttachThreadInput.call_args_list[-1].args,(10,20,False))

    def test_denied_focus_is_bounded_and_explicit(self):
        result,api=self.focus()
        self.assertEqual(result['reason'],'foreground_denied')
        self.assertEqual(api.SetForegroundWindow.call_count,3)
        self.assertEqual(api.AttachThreadInput.call_count,6)

    def test_manual_movement_prevents_focus_attempts(self):
        result,api=self.focus(busy=True)
        self.assertEqual(result['reason'],'manual_pointer_busy')
        api.SetForegroundWindow.assert_not_called()

    def test_attach_failure_never_detaches_unowned_queue(self):
        result,api=self.focus(attach=False)
        self.assertFalse(result['ready'])
        self.assertTrue(all(call.args[-1] for call in api.AttachThreadInput.call_args_list))

    def test_new_escape_cancels_before_any_focus_request(self):
        api=SimpleNamespace(GetAsyncKeyState=Mock(side_effect=[0,0x8000]),SetForegroundWindow=Mock())
        result=acquire_timer_focus(1,api,None,lambda:(0,0),clock=lambda:0)
        self.assertEqual(result['reason'],'escape_pressed')
        api.SetForegroundWindow.assert_not_called()

    def test_focus_exception_always_detaches_owned_input_queue(self):
        now=[0.]
        api=SimpleNamespace(GetAsyncKeyState=lambda k:0,GetAncestor=lambda h,n:h,
            GetForegroundWindow=lambda:2,GetWindowThreadProcessId=lambda h,p:20,
            AttachThreadInput=Mock(return_value=True),ShowWindow=Mock(),
            SetForegroundWindow=Mock(side_effect=OSError('focus denied')))
        with self.assertRaises(OSError):
            acquire_timer_focus(1,api,SimpleNamespace(GetCurrentThreadId=lambda:10),lambda:(0,0),
                clock=lambda:now[0],sleep=lambda s:now.__setitem__(0,now[0]+s))
        self.assertEqual(api.AttachThreadInput.call_args_list[-1].args,(10,20,False))

    def identity(self,original,current,confirmed=True):
        flow=object.__new__(RecordedWorkflow)
        flow.audio_folder=Path('unused');flow.last_image=np.zeros((10,10,3),dtype=np.uint8)
        flow.response_identity=Mock(return_value='unknown');flow.log=Mock()
        flow.detector=SimpleNamespace(read_question_marker=Mock(side_effect=[original,current]),last_marker_consensus=confirmed)
        with patch('integrated_app.cv2.imread',return_value=flow.last_image):
            result=flow.identity_relation((('prompt','671062'),('run','25938')),(('prompt','671082'),('run','25930')))
        return result

    def test_saved_original_and_current_agree_correct_initial_misread(self):
        good=(('prompt','671082'),('run','25930'))
        self.assertEqual(self.identity(good,good),'same')

    def test_different_saved_page_cannot_authorize_old_answers(self):
        self.assertEqual(self.identity((('prompt','671062'),('run','25938')),(('prompt','671082'),('run','25930'))),'unknown')

    def test_missing_consensus_cannot_authorize_correction(self):
        good=(('prompt','671082'),('run','25930'))
        self.assertEqual(self.identity(good,good,False),'unknown')
