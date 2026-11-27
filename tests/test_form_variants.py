import unittest
from pathlib import Path
from types import SimpleNamespace
import cv2

from vision import Detector
from rating_reader import read_rating_screen,complete_form_schema
from remote_ratings import judgments_for_form,missing_visible_controls,rating_completion


class FormVariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image=cv2.imread(str(Path(__file__).parent/'fixtures/five_dimension_form.png'))
        cls.screen=read_rating_screen(Detector(),cls.image)

    def test_actual_complete_five_dimension_form_is_not_an_ocr_hole(self):
        schema=self.screen['form_schema']
        self.assertIsNotNone(schema)
        self.assertEqual(set(schema['required_keys']),{'quality','pronunciation','naturalness','overall','factor'})
        self.assertEqual(set(schema['factor_keys']),{'quality','pronunciation','naturalness'})

    def test_compact_omni_form_recovers_all_six_rows_and_submit(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/omni_compact_vote.png'))
        screen=read_rating_screen(Detector(),image)
        self.assertIsNotNone(screen['form_schema'])
        rows={row['key']:set(row['options']) for row in screen['rows']}
        self.assertEqual(set(rows),{'quality','speaker','pronunciation','naturalness','overall','factor'})
        self.assertIn('N/A',rows['speaker'])
        self.assertEqual(rows['naturalness'],{'Response A','Response B'})
        self.assertEqual(rows['overall'],{'Response A','Response B'})
        self.assertEqual(len(screen['submit_boxes']),1)
        self.assertFalse(screen['submit_enabled'])

    def test_missing_row_or_clipped_form_cannot_remove_required_dimension(self):
        rows=[r for r in self.screen['rows'] if r['key']!='pronunciation']
        self.assertIsNone(complete_form_schema(self.image,rows,self.screen['submit_boxes'],[]))
        self.assertIsNone(read_rating_screen(Detector(),self.image[500:])['form_schema'])

    def test_omitted_speaker_uses_available_model_contrasts_and_retains_original(self):
        original={key:{'judgment':'A'} for key in ('quality','pronunciation','naturalness','speaker')}
        original['overall']={'judgment':'B','dominant_factor':'speaker',
                             'evidence':{'contrasts':[('speaker','B',8),('naturalness','A',2),('quality','A',1)]}}
        adapted=judgments_for_form(original,self.screen['form_schema'])
        self.assertNotIn('speaker',adapted)
        self.assertEqual(adapted['overall']['dominant_factor'],'naturalness')
        self.assertEqual(adapted['overall']['judgment'],'A')
        self.assertEqual(original['overall']['dominant_factor'],'speaker')
        self.assertEqual(missing_visible_controls(self.screen['rows'],adapted),[])
        record=SimpleNamespace(data={'model':{'judgments':original},'form_judgments':adapted,
                                    'form_schema':self.screen['form_schema'],'remote_ratings':{}})
        complete=rating_completion(record,self.screen)
        self.assertNotIn('speaker',complete['missing'])
        self.assertEqual(len(complete['missing']),5)

    def test_no_available_evidence_does_not_guess_factor(self):
        with self.assertRaises(RuntimeError):
            judgments_for_form({'overall':{'dominant_factor':'speaker'}},self.screen['form_schema'])
