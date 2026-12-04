import time,threading,unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2,numpy as np
from vision import Detector
from conversation_entry import entry_profile,read_entry_profile
from integrated_app import IntegratedApp


class LegacyConversationEntryTests(unittest.TestCase):
    def test_misread_title_does_not_override_complete_actual_instructions(self):
        image=np.zeros((600,900,3),np.uint8)
        heading=np.array([[10,300],[200,300],[200,320],[10,320]])
        short=[(None,'Tls Multitum Conversation Elo',.99),(heading,'Conversation A',.99)]
        detector=Mock()
        detector.ui_lines.return_value=[(None,'Two versions of the same conversation, Speaker 1 and Speaker 2. No transcript: judge only what you hear.',.99)]
        self.assertEqual(entry_profile(detector,image,short),'no_reference_listen_first')
        detector.ui_lines.assert_called_once()

    def test_reference_word_without_identity_rubric_does_not_choose_persona(self):
        image=np.zeros((600,900,3),np.uint8)
        heading=np.array([[10,300],[200,300],[200,320],[10,320]])
        detector=Mock()
        detector.ui_lines.return_value=[(None,'Compare how A and B match the reference voices in timing and pauses.',.99)]
        self.assertEqual(entry_profile(detector,image,[(heading,'Conversation A',.99)]),'unverified_conversation')

    def test_partial_family_title_only_stops_instead_of_guessing_a_type(self):
        detector=Mock();image=np.zeros((600,900,3),np.uint8)
        self.assertEqual(entry_profile(detector,image,[(None,'Tts Multitum Conversation El',.99)]),'unverified_conversation')
        detector.ui_lines.assert_not_called()
        self.assertIsNone(entry_profile(detector,image,[(None,'Unrelated audio evaluation',.99)]))

    def test_retained_2110_page_has_explicit_listen_first_instructions(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/dec03_first_entry_retry_timeout/stopped.png'))
        self.assertEqual(read_entry_profile(Detector(),image),'no_reference_listen_first')

    def test_entry_ocr_failure_is_saved_without_entering_old_player_recovery(self):
        from recovery_policy import OCRUnavailable
        with tempfile.TemporaryDirectory() as tmp:
            app=Mock(task_mode=None,audio_workflow=None,task_future=None,required_previous_marker=None,human_fields={})
            app.local_work_pending.return_value=False;app.select_window.return_value=123
            app.rating_table.get_children.return_value=[]
            for name in ('pause_min','pause_max','scroll_max','after_b_pause','short_count','short_min','short_max'):
                getattr(app,name).get.return_value=1
            event=threading.Event();app.start_task.side_effect=lambda work:work(event,Mock())
            with patch('integrated_app.Settings'),patch('integrated_app.ROOT',Path(tmp)),\
                 patch.object(IntegratedApp,'timer_restart_allowed',return_value=True),\
                 patch('integrated_app.foreground',return_value=True),\
                 patch('integrated_app.grab',return_value=(np.zeros((100,100,3),np.uint8),None)),\
                 patch('conversation_entry.read_entry_profile',side_effect=OCRUnavailable('saved failure')),\
                 patch('continuous_runner.ContinuousRunner') as legacy:
                with self.assertRaisesRegex(RuntimeError,'未进入旧 Input/A/B 搜索'):
                    IntegratedApp._run_integrated_now(app)
            legacy.assert_not_called()
            import json
            evidence=next((Path(tmp)/'artifacts/entry_routing').glob('*/route.json'))
            row=json.loads(evidence.read_text(encoding='utf-8'))
            self.assertEqual(row['state'],'failed');self.assertIn('OCRUnavailable',row['error'])
            self.assertTrue(evidence.with_name('page.png').exists())

    def test_entry_and_original_start_share_the_same_unchanged_frame_reads(self):
        from conversation_fast_start import reference_start_view
        image=np.zeros((600,900,3),np.uint8)
        def row(text,y):
            return np.array([[10,y],[250,y],[250,y+20],[10,y+20]]),text,.99
        short=[row('Tts Multiturn Conversation Elo',20),row('Conversation A',300)]
        header=[row('Two versions of the same conversation, Speaker 1 and Speaker 2. No transcript. Judge only what you hear.',100)]
        detector=Detector(ocr=Mock())
        def read(engine,crop,max_aspect):return header if crop.shape[0]==300 else short
        with tempfile.TemporaryDirectory() as tmp,patch('screen_ocr.ui_text_lines',side_effect=read) as reader,\
             patch('rating_reader.question_marker',return_value=(('prompt','16453492'),('run','32547'))),\
             patch('conversation_auto.player_rows',return_value={'A':{'name':'A'}}),\
             patch('player_pixel_cache.remember'):
            self.assertEqual(read_entry_profile(detector,image),'no_reference_listen_first')
            flow=SimpleNamespace(folder=Path(tmp),hwnd=1,detector=detector,mouse=Mock(),
                                 grab=lambda _:(image,None),scroll_page=Mock())
            self.assertIsNotNone(reference_start_view(flow))
            self.assertEqual(reader.call_count,2)
            flow.scroll_page.assert_not_called()

    def test_unreadable_native_header_does_not_start_an_enlargement_loop(self):
        image=np.zeros((800,1200,3),np.uint8)
        heading=np.array([[10,400],[200,400],[200,420],[10,420]])
        anchor=np.array([[10,200],[900,200],[900,220],[10,220]])
        lines=[(None,'Tts Multiturn Conversation Elo',.99),(heading,'Conversation A',.99)]
        detector=Mock()
        detector.ui_lines.return_value=[(anchor,'Conversation speaker 1 speaker 2',.99)]
        self.assertEqual(entry_profile(detector,image,lines),'unverified_conversation')
        detector.ui_lines.assert_called_once()

    def test_registered_native_no_reference_page_uses_the_existing_branch(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov28_no_reference_overall/page.png'))
        detector=Detector();short=detector.ui_lines(image[:round(image.shape[0]*.6)],max_aspect=24)
        self.assertEqual(entry_profile(detector,image,short),'no_reference_listen_first')

    def test_actual_first_mode_incident_routes_without_legacy_player_search(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/dec03_legacy_no_reference_route/page.png'))
        detector=Detector();began=time.monotonic()
        # This evidence screenshot is display-scaled. Missing literal words
        # must stop quickly rather than guessing or entering the legacy loop.
        self.assertEqual(read_entry_profile(detector,image),'unverified_conversation')
        self.assertLess(time.monotonic()-began,20)

    def test_title_or_missing_input_alone_never_routes(self):
        image=np.zeros((800,1200,3),np.uint8);detector=Mock()
        lines=[(None,'Tts Multiturn Conversation Elo',.99)]
        self.assertEqual(entry_profile(detector,image,lines),'unverified_conversation');detector.ui_lines.assert_not_called()
        q=np.array([[10,200],[150,200],[150,220],[10,220]])
        detector.ui_lines.return_value=[(None,'There is a reference voice. Judge who is speaking.',.99)]
        self.assertNotEqual(entry_profile(detector,image,lines+[(q,'Conversation A',.99)]),'no_reference_listen_first')

    def test_first_mode_production_worker_dispatches_to_existing_conversation(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        app=Mock(task_mode=None,audio_workflow=None,task_future=None,required_previous_marker=None,human_fields={})
        app.local_work_pending.return_value=False;app.select_window.return_value=123
        app.rating_table.get_children.return_value=[]
        for name in ('pause_min','pause_max','scroll_max','after_b_pause','short_count','short_min','short_max'):
            getattr(app,name).get.return_value=1
        event,send=threading.Event(),Mock();app.start_task.side_effect=lambda work:work(event,send)
        with patch('integrated_app.Settings'),patch('integrated_app.ROOT',Path(temporary.name)),patch.object(IntegratedApp,'timer_restart_allowed',return_value=True),\
             patch('integrated_app.foreground',return_value=True),patch('integrated_app.grab',return_value=(np.zeros((100,100,3)),None)),\
             patch('conversation_entry.entry_profile',return_value='no_reference_listen_first'),\
             patch('conversation_auto.conversation_work') as conversation,patch('continuous_runner.ContinuousRunner') as legacy:
            IntegratedApp._run_integrated_now(app)
        conversation.assert_called_once_with(app,123);conversation.return_value.assert_called_once_with(event,send)
        legacy.assert_not_called()
