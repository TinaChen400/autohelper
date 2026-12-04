import json
import unittest
import tempfile
from pathlib import Path

import cv2

from reference_delivery import OPTIONS, VARIANT, NATURALNESS, NATURAL_OPTIONS, profile, task_profile, read_form
from audio_lab.reference_delivery_review import decode, reverse_choice
from remote_ratings import choose_action


class ReferenceDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vision import Detector
        cls.detector = Detector()

    def test_real_user_screenshots_identify_expression_not_persona(self):
        folder = Path(__file__).parent/'fixtures/dec02_reference_delivery'
        for name in ('header.png','form.png'):
            image = cv2.imread(str(folder/name))
            self.assertTrue(profile(self.detector.ui_lines(image,max_aspect=120)))
        for text in ('This task is about who is speaking. Speaker 1 reference voice.',
                     'Overall Preference Rationale for Overall Preference'):
            self.assertFalse(profile([(None,text,.99)]))

    def test_real_complete_form_reads_all_five_options_and_field(self):
        image = cv2.imread(str(Path(__file__).parent/'fixtures/dec02_reference_delivery/form.png'))
        screen = read_form(self.detector,image)
        self.assertIsNotNone(screen)
        self.assertEqual(set(screen['rows'][0]['options']),set(OPTIONS))
        self.assertEqual(screen['form_schema']['required_keys'],[VARIANT])
        self.assertFalse(screen['submit_enabled'])  # all media still locked

    def test_five_choices_do_not_leak_into_old_dimensions(self):
        row = {'key':VARIANT,'selection_state':'none','options':{v:(1,1,5,5) for v in OPTIONS}}
        for value in OPTIONS:
            self.assertEqual(choose_action(row,{VARIANT:{'judgment':value}},set())[1],value)
            self.assertIsNone(choose_action({**row,'key':'overall'},{'overall':{'judgment':value}},set()))
            self.assertEqual(reverse_choice(reverse_choice(value)),value)

    def test_no_reference_naturalness_has_its_own_scale_and_required_reason(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures/dec02_naturalness_five_level/form.png'))
        self.assertEqual(task_profile(self.detector.ui_lines(image,max_aspect=120)),NATURALNESS)
        self.assertFalse(profile(self.detector.ui_lines(image,max_aspect=120)))
        self.assertIsNone(read_form(self.detector,image,NATURALNESS))  # footer is outside supplied image
        screen=read_form(self.detector,image,NATURALNESS,require_submit=False)
        self.assertIsNotNone(screen)
        self.assertEqual(set(screen['rows'][0]['options']),set(NATURAL_OPTIONS))
        self.assertEqual(screen['form_schema']['required_keys'],[NATURALNESS])
        for value in NATURAL_OPTIONS:
            row={**screen['rows'][0],'selection_state':'none'}
            self.assertEqual(choose_action(row,{NATURALNESS:{'judgment':value}},set())[1],value)
            self.assertEqual(reverse_choice(reverse_choice(value,NATURALNESS),NATURALNESS),value)

    def test_incomplete_or_generic_model_result_cannot_fill(self):
        for row in ({'choice':'A'}, {'choice':'A closer','observations':[], 'rationale':'A sounds natural.'}):
            with self.assertRaises(ValueError):
                decode(json.dumps(row))

    def test_production_writer_with_real_pixels_and_virtual_input(self):
        from scripts.replay_reference_delivery import main
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            report=main(tmp,Path(__file__).parent/'fixtures/dec02_reference_delivery/form.png',
                        result={'choice':'B closer','rationale':
                            "B follows the reference's pause after the first phrase. A stretches the final words more than the reference."})
            self.assertTrue(report['passed'])
            self.assertFalse(report['desktop_input_sent'])
            self.assertFalse(report['fresh_audio_inference'])

    def test_naturalness_writer_with_saved_body_and_explicit_synthetic_footer(self):
        from scripts.replay_reference_delivery import main
        from PIL import Image,ImageDraw,ImageFont
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            image=Image.open(Path(__file__).parent/'fixtures/dec02_naturalness_five_level/form.png')
            canvas=Image.new('RGB',(image.width,image.height+130),'white')
            canvas.paste(image,(0,0))
            pen=ImageDraw.Draw(canvas);x=image.width//2-100;y=image.height+25
            pen.rectangle((x,y,x+200,y+45),fill=(165,165,165))
            pen.text((x+35,y+9),'Submit Vote',fill='white',
                     font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',20))
            path=Path(tmp)/'explicit_synthetic_footer.png';canvas.save(path)
            report=main(tmp,path,variant=NATURALNESS,result={'choice':'A better',
                'rationale':"A has a smoother start on 'I just got'. B rushes the ending and puts too much stress on 'mail'."})
            self.assertTrue(report['passed'])

    def test_saved_result_is_bound_to_variant_identity_audio_and_code(self):
        from reference_delivery import binding,load_result
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'session.json').write_text(json.dumps({'question_marker':[['prompt','18986902'],['run','33919']],
                'question_variant':NATURALNESS,'player_order':['A','B']}))
            for name in 'AB':(folder/(name+'.wav')).write_bytes(name.encode())
            result={'state':'ready','choice':'A better','rationale':'A has a smoother start, while B rushes the ending of the same sentence.',
                    'binding':binding(folder)}
            (folder/'reference_delivery_result.json').write_text(json.dumps(result))
            self.assertEqual(load_result(folder)['choice'],'A better')
            (folder/'B.wav').write_bytes(b'changed')
            with self.assertRaises(ValueError):load_result(folder)


if __name__ == '__main__':
    unittest.main()
