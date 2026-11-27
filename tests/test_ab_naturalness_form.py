import unittest
from unittest.mock import Mock
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import cv2
import numpy as np

from rating_reader import complete_form_schema, read_rating_screen
from remote_ratings import judgments_for_form, rating_completion, consistent_preference, RatingController, needs_form_footer
from audio_lab.task_context import context_from_lines


class AbNaturalnessFormTests(unittest.TestCase):
    def test_pronunciation_directions_are_not_missing_spoken_words(self):
        for spelling in ('Pronunciation','Pranunciation'):
            text=('Here is the transcript: A place for us. ['+spelling+
                  ' instruction - not part of the text to be spoken] Say "place" as /pleis/. '
                  '[Pronunciation instruction - not part of the text to be spoken] Say "us" as /us/.')
            context=context_from_lines([(np.array([[0,0],[900,0],[900,20],[0,20]]),text,.99)])
            self.assertEqual(context['target_text'],'A place for us.')
            self.assertIn('Say "place"',context['instructions'])
            self.assertIn('Say "us"',context['instructions'])

    def test_clipped_pair_searches_down_for_footer_before_legacy_quality_rows(self):
        record=SimpleNamespace(data={})
        screen={'rows':[{'key':'naturalness'},{'key':'overall'}],'submit_boxes':[]}
        self.assertTrue(needs_form_footer(screen,record))
        screen['submit_boxes']=[(500,700,100,20)]
        self.assertFalse(needs_form_footer(screen,record))
        screen['submit_boxes']=[]
        record.data['form_schema']={'required_keys':['naturalness','overall']}
        self.assertFalse(needs_form_footer(screen,record))

    def test_actual_compact_two_row_page_is_recognized_including_b_ocr_repair(self):
        from vision import Detector
        image=cv2.imread(str(Path(__file__).parent/'fixtures/oct28_actual_two_row_form.png'))
        screen=read_rating_screen(Detector(),image)
        self.assertEqual(screen['form_schema']['required_keys'],['naturalness','overall'])
        self.assertEqual({r['key'] for r in screen['rows']},{'naturalness','overall'})
        self.assertEqual(len(screen['submit_boxes']),1)
        for row in screen['rows']:
            self.assertEqual(set(row['options']),{'Response A','Response B'})

    def test_final_reconcile_does_not_reintroduce_hidden_factor(self):
        schema={'required_keys':['naturalness','overall'],'factor_keys':[]}
        record=Mock(data={'form_schema':schema,'remote_ratings':{
            'naturalness':{'judgment':'A','source':'human'},
            'overall':{'judgment':'B','source':'model_auto'}}})
        flow=SimpleNamespace(comparison_record=record,log=Mock())
        controller=RatingController(flow)
        controller.apply_row=Mock()
        judgments={'naturalness':{'judgment':'B'},'overall':{'judgment':'B','dominant_factor':'naturalness'}}
        image=np.zeros((300,600,3),np.uint8)
        rows=[{'key':key,'selection_state':'selected','selected':'Response '+choice}
              for key,choice in [('naturalness','A'),('overall','B')]]
        _,_,conflict=controller.reconcile_preferences(image,{'rows':rows},judgments,verified_frame=True)
        self.assertFalse(conflict)
        controller.apply_row.assert_not_called()

    def setUp(self):
        self.rows=[{'key':key,'label_box':(20,y,100,20),
                    'options':{'Response A':(400,y,80,25),'Response B':(500,y,80,25)}}
                   for key,y in [('naturalness',100),('overall',190)]]
        self.lines=[(np.array([[20,30],[180,30],[180,50],[20,50]]),'Rate the Responses',.99)]

    def schema(self,box=(10,20,600,240),rows=None,submit=True):
        with patch('rating_reader.enclosed_form_boxes',return_value=[box]):
            return complete_form_schema(np.zeros((600,640,3),dtype=np.uint8),
                                        self.rows if rows is None else rows,
                                        [(450,280,100,30)] if submit else [],self.lines)

    def test_complete_pair_requires_border_submit_and_both_rows(self):
        schema=self.schema()
        self.assertEqual(schema['required_keys'],['naturalness','overall'])
        self.assertEqual(schema['factor_keys'],[])
        self.assertIsNone(self.schema(submit=False))
        self.assertIsNone(self.schema(rows=self.rows[:1]))
        self.assertIsNone(self.schema(box=(10,20,600,500)))

    def test_holistic_overall_is_preserved_and_only_two_answers_required(self):
        original={'naturalness':{'judgment':'A'},'quality':{'judgment':'B'},
                  'overall':{'judgment':'B','dominant_factor':'quality'}}
        schema=self.schema()
        adapted=judgments_for_form(original,schema)
        self.assertEqual(adapted['overall']['judgment'],'B')
        self.assertNotIn('dominant_factor',adapted['overall'])
        self.assertEqual(original['overall']['dominant_factor'],'quality')
        self.assertEqual(consistent_preference(adapted,{'naturalness':'A','overall':'B'},
                                              {'overall':'model_auto'}),{})
        rows=[dict(row,selection_state='selected',selected='Response '+adapted[row['key']]['judgment']) for row in self.rows]
        record=SimpleNamespace(data={'form_schema':schema,'form_judgments':adapted})
        self.assertEqual(rating_completion(record,{'rows':rows})['missing'],[])

    def test_screenshot_transcript_is_data_and_wrapper_is_excluded(self):
        text=('You should adjust the speaking manner, emotion, etc accordingly based on the transcript. '
              'Here is the transcript: This month, the tea blogger recommended GREEN TEA 12 times, '
              'BLACK TEA 8 times, and OOLONG TEA 5 times. So the most frequently recommended type is GREEN TEA.')
        context=context_from_lines([(np.array([[0,0],[900,0],[900,20],[0,20]]),text,.99)])
        self.assertTrue(context['supported_english_text'])
        self.assertTrue(context['target_text'].startswith('This month,'))
        self.assertNotIn('You should',context['target_text'])
