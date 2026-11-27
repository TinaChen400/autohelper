from pathlib import Path
import unittest
from unittest.mock import Mock
import cv2
import numpy as np
from rating_reader import question_marker
from vision import Detector


class MarkerRefinementTests(unittest.TestCase):
    def test_left_original_audio_header_is_searched_when_right_header_is_empty(self):
        detector=object.__new__(Detector)
        quad=np.array([[100,80],[350,80],[350,100],[100,100]])
        native=[(quad,'Prompt #10773417 Run #32611',.99)]
        detector.ui_lines=Mock(side_effect=[[],[],native])
        detector.marker_consensus=Mock(return_value=native)
        detector.compact_marker_consensus=Mock()
        image=np.zeros((1000,1900,3),np.uint8)
        result=detector.read_question_marker(image,fresh=True)
        self.assertEqual(dict(result),{'prompt':'10773417','run':'32611'})
        self.assertEqual(detector.ui_lines.call_args.args[0].shape[1],round(1900*.62))
        detector.marker_consensus.assert_called_once()
        self.assertTrue(np.array_equal(detector.marker_consensus.call_args.args[1][0][0],quad))

    def test_nov11_partial_rus_badge_recovers_literal_ids_from_pixels(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov11_conversation_identity.png'))
        # The failed live observation retained only this damaged Run label.
        quad=np.array([[1500,201],[1580,201],[1580,218],[1500,218]])
        result=Detector().partial_marker_consensus(image,[(quad,'Rus #27242',.92)])
        self.assertEqual(dict(question_marker(result or [])),{'prompt':'13589844','run':'27242'})

    def test_partial_badge_disagreement_never_binds_an_identifier(self):
        detector=object.__new__(Detector)
        quad=np.array([[400,100],[480,100],[480,118],[400,118]])
        detector.ui_lines=Mock(side_effect=[[(quad,'Prompt #13589844 Run #27242',.99)],
                                            [(quad,'Prompt #13589845 Run #27242',.99)]])
        self.assertIsNone(detector.partial_marker_consensus(
            np.zeros((300,800,3),np.uint8),[(quad,'Rus #27242',.92)]))

    def test_reference_badge_with_two_column_dot_and_rum_label(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/compact_reference_marker.png'))
        quad=np.array([[0,2],[162,2],[162,17],[0,17]])
        lines=[(quad,'Prompt #15563358 Rum29214',.89)]
        recovered=Detector().compact_marker_consensus(image,lines)
        self.assertIsNotNone(recovered)
        self.assertEqual(dict(question_marker(recovered)),{'prompt':'15563358','run':'29214'})

    def test_compact_badge_recovers_both_ids_from_the_original_pixels(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/omni_compact_marker.png'))
        quad=np.array([[0,0],[178,0],[178,18],[0,18]])
        lines=[(quad,'Promt #15235123Run #2638',.8)]
        recovered=Detector().compact_marker_consensus(image,lines)
        self.assertIsNotNone(recovered)
        self.assertEqual(dict(question_marker(recovered)),{'prompt':'15235123','run':'28380'})

    def test_actual_remote_prompt_label_confusions_preserve_literal_identifier(self):
        for label in ('Pr0mpt','Pzompt','Prompt'):
            with self.subTest(label=label):
                self.assertEqual(dict(question_marker([(None,label+' #670620Run #20782',.94)])),
                                 {'prompt':'670620','run':'20782'})
        self.assertEqual(dict(question_marker([(None,'Pr0mpt #670621 Run #20782',.94)])),
                         {'prompt':'670621','run':'20782'})
        self.assertEqual(dict(question_marker([(None,'Product #670620 Run #20782',.94)])),{'run':'20782'})
        self.assertFalse(question_marker([(None,'Pr0mpt #670620 Run #20782',.5)]))

    def test_original_pixels_correct_reduced_page_digit_error(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/question_marker_24062.png'))
        lines=[(np.array([[20,8],[248,8],[248,28],[20,28]]),'Prompt 10773526 Run 24962',.99)]
        result=Detector().refine_marker_lines(image,lines)
        self.assertEqual(dict(question_marker(result)),{'prompt':'10773526','run':'24062'})

    def test_both_damaged_field_labels_still_trigger_native_header_fallback(self):
        detector=object.__new__(Detector)
        native=[(np.array([[10,8],[200,8],[200,25],[10,25]]),'Prompt #670620Run #20782',.94)]
        detector.ui_lines=Mock(return_value=native)
        reduced=[(np.array([[1023,202],[1172,202],[1172,218],[1023,218]]),
                  'Pzonpt #670620 Run_#20782',.90)]
        result=detector.refine_marker_lines(np.zeros((1074,1824,3),np.uint8),reduced)
        self.assertEqual(dict(question_marker(result)),{'prompt':'670620','run':'20782'})
        detector.ui_lines.assert_called_once()
        self.assertGreater(result[-1][0][:,0].min(),1824*.62)

    def test_incomplete_native_header_gets_enlarged_without_guessing_missing_fields(self):
        detector=object.__new__(Detector)
        quad=np.array([[10,8],[200,8],[200,25],[10,25]])
        detector.ui_lines=Mock(side_effect=[[(quad,'Run #20782',.94)],
                                          [(quad*2,'Prompt #670620 Run #20782',.94)]])
        self.assertEqual(dict(detector.read_question_marker(np.zeros((1074,1824,3),np.uint8))),
                         {'prompt':'670620','run':'20782'})
        self.assertEqual(detector.ui_lines.call_count,2)

    def test_header_fallback_keeps_partial_evidence_if_no_better_read_is_available(self):
        detector=object.__new__(Detector)
        detector.ui_lines=Mock(return_value=[])
        lines=[(np.array([[10,10],[90,10],[90,20],[10,20]]),'Run #20782',.99)]
        result=detector.refine_marker_lines(np.zeros((40,100,3),np.uint8),lines)
        self.assertIs(result,lines)

    def test_failed_refinement_retains_existing_evidence(self):
        detector=object.__new__(Detector)
        detector.ui_lines=Mock(return_value=[])
        lines=[(np.array([[10,10],[90,10],[90,20],[10,20]]),'Prompt 10773526 Run 24062',.99)]
        result=detector.refine_marker_lines(np.zeros((40,100,3),np.uint8),lines)
        self.assertIs(result,lines)

    def test_misread_prompt_label_is_recovered_using_neighboring_run_field(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/question_marker_670528.png'))
        lines=[(np.array([[58,8],[271,8],[271,30],[58,30]]),'Pzompt #670528Run #20782',.95)]
        result=Detector().refine_marker_lines(image,lines)
        self.assertEqual(dict(question_marker(result)),{'prompt':'670528','run':'20782'})

if __name__=='__main__':unittest.main()
