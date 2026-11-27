import json
from pathlib import Path
import tempfile
import unittest
import threading
from unittest.mock import Mock,patch
from audio_lab.question_history import find_history


class QuestionHistoryTests(unittest.TestCase):
    def test_daily_new_question_keeps_its_own_model_and_does_not_load_prior_answers(self):
        from integrated_app import RecordedWorkflow
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            (folder/'pipeline_status.json').write_text(json.dumps({'state':'draft_ready'}))
            flow=object.__new__(RecordedWorkflow)
            flow.audio_folder=folder;flow.event=threading.Event();flow.analysis_done=threading.Event()
            flow.chain_finished_at=10;flow.stop_audio=Mock();flow.log=Mock()
            flow.comparison_record=Mock(data={'model':{'judgments':{'quality':{'judgment':'A'}}}})
            with patch('integrated_app.subprocess.Popen'), \
                 patch('audio_lab.question_history.find_history',return_value={
                    'reused_judgments':{'quality':{'judgment':'B'}}}) as history:
                flow.finish_audio_and_analyze()
            history.assert_not_called()
            self.assertEqual(flow.comparison_record.data['model']['judgments']['quality']['judgment'],'A')
            self.assertTrue(flow.analysis_done.is_set())
            flow.comparison_record.update.assert_called_with(question_history={
                'mode':'new_question_only','matches':[],'reused_judgments':{}})

    def test_same_text_different_audio_never_reuses_answer(self):
        with tempfile.TemporaryDirectory() as root:
            a,b=Path(root)/'a',Path(root)/'b'
            for folder in (a,b):
                folder.mkdir()
                (folder/'task_context.json').write_text(json.dumps({'target_text':'The same spoken sentence.'}))
                (folder/'session.json').write_text(json.dumps({'player_order':['A','B']}))
                for name in ('A','B'):(folder/f'{name}.wav').write_bytes(name.encode())
            (a/'comparison.json').write_text(json.dumps({'submission_observation':{'server_success_verified':True},
                'remote_ratings':{'quality':{'judgment':'A','source':'human_remote'}}}))
            self.assertEqual(find_history(b)['reused_judgments']['quality']['judgment'],'A')
            (b/'B.wav').write_bytes(b'other audio')
            result=find_history(b)
            self.assertTrue(result['matches'])
            self.assertEqual(result['reused_judgments'],{})
            (b/'B.wav').write_bytes(b'B')
            (a/'comparison.json').write_text(json.dumps({'remote_ratings':{'quality':{'judgment':'A','source':'model_auto'}}}))
            self.assertEqual(find_history(b)['reused_judgments'],{})
