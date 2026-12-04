import json,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2,numpy as np
from vision import Detector
from conversation_auto import ConversationAuto
from conversation_fast_start import reference_start_view
from conversation_task_profile import no_reference_start_profile,delivery_profile

FIX=Path(__file__).parent/'fixtures/nov28_no_reference_overall/page.png'

class NoReferenceListenFirstTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image=cv2.imread(str(FIX));cls.detector=Detector()
        cls.temp=tempfile.TemporaryDirectory()
        f=SimpleNamespace(folder=Path(cls.temp.name),identity=(),detector=cls.detector,hwnd=1,
            mouse=Mock(),grab=lambda h:(cls.image,None),scroll_page=Mock())
        cls.view=reference_start_view(f)
        cls.observation=json.loads((f.folder/'no_reference_start_observation.json').read_text())
        f.scroll_page.assert_not_called()

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_real_saved_pixels_recognize_separate_listen_first_variant(self):
        self.assertIsNotNone(self.view)
        profile=no_reference_start_profile(self.view[1])
        self.assertFalse(profile['output_schema_confirmed'])
        self.assertEqual(profile['capture_order'],['A','B'])
        self.assertLess(self.observation['elapsed_seconds'],20)
        full=self.detector.ui_lines(self.image,max_aspect=120)
        actual=delivery_profile([{'text':t,'score':s} for _,t,s in full])
        self.assertIsNotNone(actual)
        self.assertEqual(actual['required_answers'],['overall'])
        self.assertEqual(actual['minimum_characters'],50)

    def test_title_only_or_reference_instructions_cannot_take_shortcut(self):
        self.assertIsNone(no_reference_start_profile([(None,'Tts Multiturn Conversation Elo',1.)]))
        self.assertIsNone(no_reference_start_profile(self.view[1]+[(None,'Speaker 1 reference',1.)]))

    def test_production_run_starts_before_form_navigation_then_records_A_B(self,view=None):
        view=self.view if view is None else view
        with tempfile.TemporaryDirectory() as tmp:
            f=ConversationAuto.__new__(ConversationAuto);f.folder=Path(tmp)
            f.identity=();f.fast_reference_start=True;f.detector=Mock();f.detector.read_question_marker=None
            f.mark_phase=Mock();f.status=Mock();f.bind_identity_pixels=Mock()
            f.pin_saved_identity_pixels=lambda image,identity:identity
            order=[];f.ensure_listening_started=lambda initial:order.append('start')
            f.record=lambda n:order.append(n)
            f.analyze_and_fill=lambda **kw:order.append('analysis_and_actual_form')
            f.top=Mock(side_effect=AssertionError('Repeated top navigation'))
            f.replay_driver=None;f.stop_capture=Mock();f.save_capture_recovery_plan=Mock()
            with patch('conversation_fast_start.reference_start_view',return_value=view), \
                 patch('conversation_form_prefetch.prepare',side_effect=AssertionError('Premature form scan')), \
                 patch('audio_lab.runtime_health.require_cuda'), \
                 patch('conversation_resume.same_question_recording_sources',return_value=[]):
                f.run()
            self.assertEqual(order,['start','A','B','analysis_and_actual_form'])
            f.top.assert_not_called()

    def test_visible_gate_starts_without_matching_old_instruction_template(self):
        # Real saved pixels and recognized controls; only the old rubric
        # classifier is unavailable. The gate must not trigger a form detour.
        with patch('conversation_task_profile.no_reference_start_profile',return_value=None):
            self.test_production_run_starts_before_form_navigation_then_records_A_B(self.saved_gate_view())

    def saved_gate_view(self):
        source=Path('tests/fixtures/nov27_start_gate_false_reject')
        saved=json.loads((source/'second_observation.json').read_text())
        return (cv2.imread(str(source/'page.png')),
            [(np.array(r['box']),r['text'],r['score']) for r in saved['lines']],saved['players'])

    def test_visible_gate_below_old_height_cutoff_does_not_scroll(self):
        from copy import deepcopy
        image,lines,players=deepcopy(self.saved_gate_view())
        self.assertTrue(any('start listening'==t.lower().strip() for _,t,s in lines))
        players['A']['header']=(100,round(image.shape[0]*.8),125,24)
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.observe=Mock(return_value=(image,lines,players));flow.scroll_page=Mock();flow.mouse=Mock()
        self.assertIs(flow.top()[0],image)
        flow.scroll_page.assert_not_called();flow.mouse.wait.assert_not_called()

if __name__=='__main__':unittest.main()
