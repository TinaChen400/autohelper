import threading
import tempfile
import wave
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from integrated_app import RecordedWorkflow
from local_short_listen import play


class PendingModelShortListenTests(unittest.TestCase):
    def test_real_current_form_is_prefetched_then_reused_without_second_ocr(self):
        import cv2
        from vision import Detector
        flow=object.__new__(RecordedWorkflow)
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov24_1234_overall_preterence.png'))
        flow.snapshot=Mock(return_value=image);flow.detector=Detector();flow.log=Mock()
        flow.audio_folder=Path('.')
        flow.question_marker=(('prompt','18103197'),('run','32978'))
        flow.prefetch_rating_form()
        self.assertEqual(flow.rating_prefetch['screen']['form_schema']['required_keys'],['overall'])
        with patch('rating_reader.read_rating_screen',side_effect=AssertionError('must reuse identical form pixels')):
            self.assertIsNotNone(flow.cached_rating_screen(image.copy()))
            changed=image.copy();changed[800,500]=0
            self.assertIsNone(flow.cached_rating_screen(changed))
            flow.question_marker=(('prompt','99999999'),('run','32978'))
            self.assertIsNone(flow.cached_rating_screen(image))

    def test_model_completion_interrupts_local_sound_without_waiting_for_clip_end(self):
        done=threading.Event();backend=Mock(SND_FILENAME=1,SND_ASYNC=2,SND_NODEFAULT=4)
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'A.wav'
            with wave.open(str(source),'wb') as audio:
                audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(8000)
                audio.writeframes(b'\0\0'*8000)
            waits=[]
            def wait(seconds):waits.append(seconds);done.set()
            self.assertFalse(play(source,1,done.is_set,wait,backend=backend))
        self.assertEqual(len(waits),1)
        self.assertLessEqual(waits[0],.04)
        self.assertEqual(backend.PlaySound.call_args.args,(None,0))

    def test_pending_models_use_webpage_and_never_saved_audio(self):
        flow=object.__new__(RecordedWorkflow)
        flow.analysis_done=threading.Event();flow.capture_verified=True
        flow.prefetch_rating_form=Mock();flow.log=Mock()
        with patch('local_short_listen.play') as local, patch('workflow.Workflow.opening_previews') as webpage:
            flow.opening_previews()
        webpage.assert_called_once_with()
        local.assert_not_called()
        flow.prefetch_rating_form.assert_called_once()

    def test_result_during_prefetch_prevents_any_web_short_listen(self):
        flow=object.__new__(RecordedWorkflow)
        flow.analysis_done=threading.Event();flow.capture_verified=True
        flow.prefetch_rating_form=Mock(side_effect=flow.analysis_done.set)
        with patch('workflow.Workflow.opening_previews') as webpage:
            flow.opening_previews()
        webpage.assert_not_called()

    def test_unverified_capture_never_replays(self):
        flow=object.__new__(RecordedWorkflow)
        flow.analysis_done=threading.Event();flow.log=Mock()
        with patch('workflow.Workflow.opening_previews') as webpage:
            flow.opening_previews()
        webpage.assert_not_called()

    def test_ready_model_does_not_start_short_listening(self):
        flow=object.__new__(RecordedWorkflow)
        flow.analysis_done=threading.Event();flow.analysis_done.set()
        with patch('local_short_listen.play') as player:flow.opening_previews()
        player.assert_not_called()
