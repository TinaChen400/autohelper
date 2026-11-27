import unittest
from unittest.mock import patch
from audio_lab.dialogue_reward_candidate import DialogueCandidateScorer
from audio_lab.dialogue_reward import DialogueScorer


class DialogueCandidateFormatTests(unittest.TestCase):
    def test_reward_prompt_added_without_mutating_audio_messages(self):
        scorer=object.__new__(DialogueCandidateScorer)
        messages=[{'role':'user','content':[{'type':'audio','audio':'local.wav'}]}]
        with patch.object(DialogueScorer,'_score',return_value={'reward':0}) as call:
            scorer._score(messages,[])
        sent=call.call_args.args[0]
        self.assertEqual(sent[0]['role'],'system')
        self.assertIn('FINAL TURN',sent[0]['content'][0]['text'])
        self.assertEqual(sent[1:],messages)
        self.assertEqual(len(messages),1)
