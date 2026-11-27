import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from conversation_auto import ConversationAuto


class ResultVisibilityTests(unittest.TestCase):
    def test_saved_review_can_display_before_replay_finishes(self):
        with tempfile.TemporaryDirectory() as folder:
            flow=ConversationAuto.__new__(ConversationAuto)
            flow.folder=Path(folder);flow.send=Mock()
            result={'judgments':{'overall':{'judgment':'Unknown'}}}
            (flow.folder/'conversation_review.json').write_text(json.dumps(result),encoding='utf-8')
            flow.publish_review()
            kind,payload=flow.send.call_args.args
            self.assertEqual(kind,'conversation_result')
            self.assertEqual(payload['judgments'],result['judgments'])

    def test_missing_marker_retries_native_reader_without_changing_identity(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.identity=(('prompt','13589771'),('run','27242'))
        flow.top=Mock(return_value=('pixels',[],{}));flow.mouse=Mock()
        flow.mouse.interference_count=3;flow.detector=Mock()
        flow.detector.read_question_marker.side_effect=[(),flow.identity]
        with patch('conversation_auto.question_marker',return_value=()):
            flow.verify_replay_identity()
        self.assertEqual(flow.detector.read_question_marker.call_count,2)
        self.assertEqual(flow.replay_revision,3)

    def test_readable_different_prompt_never_reuses_old_answers(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.identity=(('prompt','13589771'),);flow.top=Mock(return_value=('pixels',[],{}))
        flow.detector=Mock();flow.detector.read_question_marker.return_value=(('prompt','99999999'),)
        with patch('conversation_auto.question_marker',return_value=()):
            with self.assertRaisesRegex(RuntimeError,'题号不一致'):flow.verify_replay_identity()
