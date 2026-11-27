import unittest
from audio_lab.conversation_review import parse_choice,resolve_pair,original_choice,PAIR_CHOICES,SOURCE_CHOICES

class ConversationReviewTests(unittest.TestCase):
    def test_preserve_literal_first_line_and_reject_body_guess(self):
        self.assertEqual(parse_choice('A\nEVIDENCE: delivery',PAIR_CHOICES),'A')
        self.assertEqual(parse_choice('Human recording.\nNatural',SOURCE_CHOICES),'Human recording')
        self.assertEqual(parse_choice('A, EVIDENCE: speech vs noise',PAIR_CHOICES),'A')
        self.assertEqual(parse_choice('I think A is better',PAIR_CHOICES),'Unknown')
    def test_swapped_order_maps_back(self):
        self.assertEqual(original_choice('A',('B','A')),'B')
        self.assertEqual(resolve_pair('B','A'),('B','consistent_review'))
    def test_first_position_bias_is_not_majority_vote(self):
        self.assertEqual(resolve_pair('A','A')[0],'Unknown')
    def test_focused_contradiction_abstains(self):
        self.assertEqual(resolve_pair('B','A','A')[0],'Unknown')
        self.assertEqual(resolve_pair('Both Good','Both Good','Both Good')[0],'Both Good')
    def test_multiple_choice_lines_rejected(self):
        self.assertEqual(parse_choice('CHOICE: A\nCHOICE: B',PAIR_CHOICES),'Unknown')
    def test_markdown_wrapped_exact_choices_are_not_lost(self):
        self.assertEqual(parse_choice('**CHOICE: A**\nEvidence: timing',PAIR_CHOICES),'A')
        self.assertEqual(parse_choice('**CHOICE:** Both Good',PAIR_CHOICES),'Both Good')
        self.assertEqual(parse_choice('**Both Good**',PAIR_CHOICES),'Both Good')
        self.assertEqual(parse_choice('**CHOICE: A**\n**CHOICE: B**',PAIR_CHOICES),'Unknown')
        self.assertEqual(parse_choice('**CHOICE: A, Both Good**',PAIR_CHOICES),'Unknown')
