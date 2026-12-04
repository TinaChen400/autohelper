"""Real Dec 1 pixels: heading typo must not route to legacy quality rows."""
import json,shutil,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import cv2
from vision import Detector
from rating_reader import read_rating_screen,is_overall_rationale_heading
from remote_ratings import judgments_for_form,hidden_earlier_row
from legacy_rationale import complete,prepare_field

FIXTURE=Path(__file__).parent/'fixtures/dec01_inline_heading'

class InlineHeadingIncidentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.detector=Detector()

    def test_alias_is_limited_to_observed_overall_rationale_heading(self):
        self.assertTrue(is_overall_rationale_heading('Rationate for Overall Preference * (minimum 50 characters)'))
        for text in ('Rationale for audio quality','Rationalize overall preference','Rationale for speaker likeness'):
            self.assertFalse(is_overall_rationale_heading(text))

    def test_real_user_partial_form_is_overall_only_and_existing_text_is_preserved(self):
        image=cv2.imread(str(FIXTURE/'user_partial.png'))
        screen=read_rating_screen(self.detector,image)
        self.assertEqual(screen['form_schema']['required_keys'],['overall'])
        self.assertTrue(screen['form_schema']['rationale_required'])
        self.assertEqual(screen['rows'][0]['selected'],'Response B')
        model=json.loads((FIXTURE/'evaluation_decisions.json').read_text(encoding='utf-8'))['judgments']
        judgments=judgments_for_form(model,screen['form_schema'])
        self.assertEqual(set(judgments),{'overall'})
        self.assertIsNone(hidden_earlier_row(screen['rows'],SimpleNamespace(data={}),judgments,set()))
        with tempfile.TemporaryDirectory() as tmp:
            flow=SimpleNamespace(audio_folder=Path(tmp),detector=self.detector,mouse=Mock(),direct_result_fill=True)
            prepare_field(flow,image,screen)
            controller=SimpleNamespace(flow=flow,record=SimpleNamespace(data={}))
            with self.assertRaisesRegex(RuntimeError,'已有文字'):
                complete(controller,image,screen,judgments)
            flow.mouse.type_ascii.assert_not_called()
            flow.mouse.click_box.assert_not_called()

    def test_real_blank_form_reaches_production_choice_and_rationale_with_virtual_input(self):
        from scripts.replay_nov24_overall_form import main
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            folder=Path(tmp)
            for name in ('A.wav','B.wav','session.json','task_context.json'):
                shutil.copy2(FIXTURE/name,folder/name)
            shutil.copy2(FIXTURE/'evaluation_decisions.json',folder/'model_validation.json')
            main(folder,FIXTURE/'blank_form.png')
            report=json.loads((folder/'form_replay_report.json').read_text(encoding='utf-8'))
            self.assertTrue(report['rationale_verified'])
            self.assertEqual([a['type'] for a in report['actions']],['choice','field_focus','type'])
            self.assertFalse(report['desktop_input_sent'])
