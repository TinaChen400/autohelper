import unittest
from conversation_task_profile import delivery_profile

LAYOUT='Conversation A Conversation B Compare the two conversations Rationale for Overall Preference '
def lines(text):return [{'text':text,'score':.99}]

class ProfileTests(unittest.TestCase):
    def test_single_narrator_in_this_mode_retains_its_actual_layout(self):
        p=delivery_profile(lines(LAYOUT+'Tts Multiturn Conversation Elo This ad has a single narrator voice'))
        self.assertEqual(p['speaker_mode'],'single_narrator')
        self.assertEqual(p['required_answers'],['overall'])
        self.assertEqual(delivery_profile(lines(LAYOUT+'Tts Multiturn Conversation Elo'))['speaker_mode'],'two_speaker')

    def test_instruction_exclusion_is_specific_to_each_question(self):
        text=LAYOUT+'Tts Multiturn Conversation Elo'
        overall=delivery_profile(lines(text))
        delivery=delivery_profile(lines(text+' NOT which voices you like or the audio quality'))
        self.assertEqual(overall['scope'],'conversation_overall')
        self.assertEqual(delivery['scope'],'spoken_delivery')
        self.assertNotEqual(overall['id'],delivery['id'])

    def test_exact_variant_retains_this_questions_requirements(self):
        p=delivery_profile(lines(LAYOUT+'Tts Multiturn Conversation Elo Minimum 100 characters'))
        self.assertEqual(p['minimum_characters'],100)
        self.assertEqual(p['required_answers'],['overall'])
        changed=delivery_profile(lines(LAYOUT+'Tts Multiturn Conversation Elo Minimum 50 characters'))
        self.assertNotEqual(p['instruction_sha256'],changed['instruction_sha256'])

    def test_old_multi_dimension_conversation_remains_separate(self):
        for extra in ['Conversational responsiveness','Conversational naturalness','Human likeness','Speaker similarity']:
            self.assertIsNone(delivery_profile(lines('Tts Multiturn Conversation Elo '+extra)))

    def test_generic_delivery_instruction_cannot_repurpose_other_tasks(self):
        instruction='Judge how it is spoken NOT which voices you like or the audio quality'
        self.assertIsNone(delivery_profile(lines(instruction)))
        self.assertIsNone(delivery_profile(lines('Single narrator '+instruction)))
        self.assertIsNotNone(delivery_profile(lines('Conversation A Conversation B Compare the two conversations Rationale for Overall Preference '+instruction)))

    def test_low_confidence_title_is_not_a_route(self):
        self.assertIsNone(delivery_profile([{'text':'Tts Multiturn Conversation Elo','score':.4}]))

    def test_mode_or_task_title_alone_cannot_select_a_question_type(self):
        self.assertIsNone(delivery_profile(lines('Tts Multiturn Conversation Elo')))

    def test_only_a_new_locked_unheard_page_allows_header_navigation(self):
        from conversation_task_profile import new_unheard_delivery_page
        text=LAYOUT+'Tts Multiturn Conversation Elo Start listening Heard 0% Heard 0% Unlocks after both conversations are heard in full'
        self.assertTrue(new_unheard_delivery_page([(None,text,.99)]))
        for changed in (text.replace('Heard 0%','Heard in full',1),text.replace('Unlocks after both conversations are heard in full',''),text+' Human likeness'):
            self.assertFalse(new_unheard_delivery_page([(None,changed,.99)]))
