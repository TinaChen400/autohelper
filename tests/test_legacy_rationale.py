import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2
from vision import Detector
from rating_reader import read_rating_screen
from remote_ratings import judgments_for_form
from conversation_rationale import locate
from legacy_rationale import complete


class LegacyRationaleTests(unittest.TestCase):
    def test_prepared_field_types_without_relocating_or_rereading_placeholder(self):
        import numpy as np
        from legacy_rationale import prepare_field
        image=np.full((400,900,3),255,np.uint8)
        text='B has longer pauses. A keeps a tighter pace overall.'
        row={'key':'overall','selected':'Response A','selection_state':'selected'}
        screen={'rows':[row],'submit_boxes':[(400,350,40,20)]}
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);(folder/'task_context.json').write_text('{}')
            flow=SimpleNamespace(audio_folder=folder,direct_result_fill=True,detector=Mock(),
                mouse=Mock(),snapshot=Mock(return_value=image))
            controller=SimpleNamespace(flow=flow,guard_question=Mock(),record=SimpleNamespace(data={}))
            flow.mouse.fast_reason_typing=True
            flow.mouse.type_ascii.side_effect=lambda text:self.assertIs(flow.mouse.fast_reason_typing,False)
            with patch('legacy_rationale.locate',return_value=(100,200,650,100)) as locate_field, \
                 patch('legacy_rationale.field_text',side_effect=['',text]) as read_field, \
                 patch('legacy_rationale.empty_field_press',return_value=(110,270,20,10)), \
                 patch('localized_justification.load_localized_evidence',side_effect=ValueError('none')), \
                 patch('rationale_style.evidence_reason',return_value=text), \
                 patch('rating_reader.refresh_selections',return_value=[row]), \
                 patch('rating_reader.submit_enabled',return_value=True):
                flow.detector.ui_lines.return_value=[]
                prepare_field(flow,image,screen)
                def click_with_pointer(*args,**kwargs):
                    # Remote pointer/focus pixels change only after the checked
                    # blank frame. No extra snapshot is needed before typing.
                    flow.snapshot.side_effect=AssertionError('no pointer-time recheck')
                    kwargs['before_press']()
                    flow.snapshot.side_effect=None
                flow.mouse.click_box.side_effect=click_with_pointer
                complete(controller,image,screen,{'overall':{'judgment':'A'}})
            self.assertEqual(locate_field.call_count,1)
            self.assertEqual(read_field.call_count,2)  # preparation + final readback
            self.assertEqual(flow.detector.ui_lines.call_count,1)
            flow.mouse.type_ascii.assert_called_once_with(text)
            flow.mouse.move.assert_not_called()
            self.assertIs(flow.mouse.fast_reason_typing,True)

    def test_nov24_real_terminal_form_reaches_overall_and_placeholder_field(self):
        from legacy_rationale import is_placeholder
        from conversation_rationale import field_text
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov24_b_terminal_28.png'))
        detector=Detector();screen=read_rating_screen(detector,image)
        self.assertEqual(screen['form_schema']['required_keys'],['overall'])
        field=locate(detector.ui_lines(image,max_aspect=120),image,detector)
        self.assertTrue(is_placeholder(field_text(detector,image,field)))
        self.assertFalse(is_placeholder('I prefer A because its delivery is more natural.'))

    def test_nov24_writer_can_locate_failed_charactars_frame(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov24_rationale_charactars.png'))
        detector=Detector()
        self.assertIsNotNone(locate(detector.ui_lines(image,max_aspect=120),image,detector))

    def test_nov24_quick_reolay_is_not_a_new_rating(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov24_quick_reolay.png'))
        screen=read_rating_screen(Detector(),image)
        self.assertEqual(screen['unrecognized_rows'],[])
        self.assertEqual([row['key'] for row in screen['rows']],['overall'])

    def test_nov24_orange_overall_and_empty_rationale_are_complete_forms(self):
        detector=Detector()
        for name in ('nov24_orange_overall_blocked.png','nov24_empty_overall_rationale.png'):
            image=cv2.imread(str(Path(__file__).parent/'fixtures'/name))
            screen=read_rating_screen(detector,image)
            self.assertEqual(screen['form_schema']['required_keys'],['overall'])
            self.assertTrue(screen['form_schema']['rationale_required'])
            self.assertEqual(screen['rows'][0]['selected'],'Response B')
            self.assertEqual(set(screen['rows'][0]['options']),{'Response A','Response B'})

    def test_audio_only_fallback_does_not_invent_passage_details(self):
        from justification_content import brief_reason
        arguments=({'overall':{'judgment':'A'}},{'overall':'A'},'Explain your overall preference in at least 50 characters.')
        context={'context_variant':'audio_only','target_text':''}
        first=brief_reason(*arguments,context=context,minimum=50)
        second=brief_reason(*arguments,context=context,minimum=50,recent=[first])
        self.assertGreaterEqual(len(first),50)
        self.assertNotEqual(first,second)
        self.assertIn('slight',first)
        for word in ('parenthetical','word endings','pause','pitch','pronunciation'):
            self.assertNotIn(word,first)

    def test_audio_only_notice_is_not_a_pronunciation_target(self):
        from audio_lab.task_context import context_from_lines
        text='Prompt #18102306 Run #32734 Inputs No transcript is shown for this comparison. Listen to both responses and judge only what you hear.'
        context=context_from_lines([([[0,0],[800,0],[800,30],[0,30]],text,.99)],allow_plain=True)
        self.assertEqual(context['target_text'],'')
        self.assertFalse(context['supported_english_text'])
        self.assertEqual(context['context_variant'],'audio_only')

    def test_overall_only_reason_uses_authorized_preference_wording(self):
        from justification_content import brief_reason,PREFERENCE_REASONS
        question='Explain your overall preference in at least 50 characters. Judge naturalness, prosody, pacing and pronunciation, not voice timbre or audio quality.'
        text=brief_reason({'overall':{'judgment':'A'}},{'overall':'A'},question,context={},minimum=50)
        self.assertGreaterEqual(len(text),50)
        allowed=[value.format(winner='A') for _,value in PREFERENCE_REASONS]
        for sentence in text.rstrip('.').split('. '):
            self.assertIn(sentence+'.',allowed)

    def test_selected_overall_row_is_not_lost_when_page_ocr_omits_b(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures'/'nov21_selected_overall_desktop.png'))
        screen=read_rating_screen(Detector(),image)
        self.assertEqual(len(screen['rows']),1)
        row=screen['rows'][0]
        self.assertEqual(row['key'],'overall')
        self.assertEqual(row['selected'],'Response A')
        self.assertEqual(row['selection_state'],'selected')
        self.assertEqual(set(row['options']),{'Response A','Response B'})

    def test_real_form_requires_only_overall_and_inline_rationale(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures'/'nov21_overall_rationale.png'))
        detector=Detector();screen=read_rating_screen(detector,image)
        schema=screen['form_schema']
        self.assertEqual(schema['required_keys'],['overall'])
        self.assertTrue(schema['rationale_required'])
        self.assertIsNotNone(locate(detector.ui_lines(image,max_aspect=120),image,detector))
        votes=judgments_for_form({'overall':{'judgment':'A'},'quality':{'judgment':'A'},
            'naturalness':{'judgment':'B'}},schema)
        self.assertEqual(votes,{'overall':{'judgment':'B'}})

    def test_inline_writer_types_once_and_verifies_without_submit(self):
        import numpy as np
        image=np.full((400,900,3),255,np.uint8)
        text='I prefer B because the pauses in the recorded phrase follow its wording more naturally.'
        row={'key':'overall','selected':'Response B','selection_state':'selected'}
        screen={'rows':[row],'submit_boxes':[(400,350,40,20)]}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'task_context.json').write_text('{}')
            flow=SimpleNamespace(audio_folder=folder,detector=Mock(),mouse=Mock(),snapshot=Mock(return_value=image))
            controller=SimpleNamespace(flow=flow,guard_question=Mock(),record=SimpleNamespace(data={}))
            with patch('legacy_rationale.locate',return_value=(100,200,650,100)), \
                 patch('legacy_rationale.field_text',side_effect=['','',text]), \
                 patch('legacy_rationale.empty_field_press',return_value=(110,270,20,10)), \
                 patch('localized_justification.load_localized_evidence',side_effect=ValueError('No cached evidence')) as local, \
                 patch('rationale_style.evidence_reason',return_value=text), \
                 patch('rating_reader.refresh_selections',return_value=[row]), \
                 patch('rating_reader.submit_enabled',return_value=True):
                flow.detector.ui_lines.return_value=[]
                flow.mouse.click_box.side_effect=lambda *a,**kw:kw['before_press']()
                _,result=complete(controller,image,screen,{'overall':{'judgment':'B'}})
            local.assert_called_once_with(flow,allow_inference=False)
            flow.mouse.type_ascii.assert_called_once_with(text)
            self.assertTrue(result['submit_enabled'])
            self.assertEqual(json.loads((folder/'legacy_overall_rationale.json').read_text())['state'],'verified')
