import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont

FIX=Path(__file__).parent/'fixtures/dec02_placeholder_media_loop'


class PlaceholderMediaLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vision import Detector
        from conversation_rationale import locate
        cls.detector=Detector();cls.image=cv2.imread(str(FIX/'before_fill.png'))
        cls.field=locate(cls.detector.ui_lines(cls.image,max_aspect=120),cls.image,cls.detector)

    def test_real_truncated_placeholder_is_verified_in_its_existing_field(self):
        from conversation_rationale import field_text,verify_clipped_placeholder
        contents=field_text(self.detector,self.image,self.field)
        # GPU may read the complete tail that CPU historically missed. Keep
        # exercising the actual clipped-input recovery without demanding an
        # OCR failure from the new backend.
        if contents.endswith('both are bad.'):
            from conversation_rationale import OVERALL_PLACEHOLDER
            contents=OVERALL_PLACEHOLDER.split('If you chose')[0]+'If you chose'
        accepted,proof=verify_clipped_placeholder(self.detector,self.image,self.field,contents)
        self.assertTrue(accepted,proof)
        self.assertEqual(len(proof['tail_reads']),2)

    def replay(self,user_text=None):
        from conversation_rationale import complete
        image=self.image.copy();field=self.field;actions=[]
        font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',16)
        def paint(text):
            nonlocal image
            canvas=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(canvas)
            x,y,w,h=field;draw.rectangle((x+3,y+3,x+w-3,y+h-3),fill='white')
            draw.text((x+10,y+10),text,font=font,fill=(35,35,35))
            image=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR)
        if user_text:paint(user_text)
        comment=json.loads((FIX/'grounded_comment.json').read_text(encoding='utf-8'))
        result=json.loads((FIX/'conversation_review.json').read_text(encoding='utf-8'))
        screen=json.loads((FIX/'rating_form_cache.json').read_text(encoding='utf-8'))
        class Mouse:
            fast_reason_typing=False
            def click_box(self,*a,before_press=None,**kw):
                if before_press:before_press()
                actions.append('field_focus')
            def type_ascii(self,text,**kw):paint(text);actions.append('type')
            def move(self,*a,**kw):pass
            def wait_observation(self,*a):pass
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            folder=Path(tmp);(folder/'grounded_comment.json').write_text(json.dumps(comment),encoding='utf-8')
            flow=SimpleNamespace(folder=folder,identity=comment['question_identity'],detector=self.detector,
                mouse=Mouse(),hwnd=1,grab=lambda hwnd:(image.copy(),None),status=Mock())
            with patch('conversation_rationale.generate_text',return_value=comment['text']):
                try:
                    complete(flow,result,{'overall':'A'},image.copy(),screen)
                finally:
                    self.last_actions=list(actions)
            saved=json.loads((folder/'overall_rationale.json').read_text(encoding='utf-8'))
            return saved,actions

    def test_production_writer_fills_real_blank_field_once_with_virtual_input(self):
        saved,actions=self.replay()
        self.assertEqual(saved['state'],'filled_verified')
        self.assertEqual(actions,['field_focus','type'])

    def test_genuine_user_text_is_preserved_and_is_not_a_media_retry(self):
        from conversation_rationale import RationaleBlocked
        with self.assertRaises(RationaleBlocked):self.replay('I already wrote my own reason here. Please keep this text.')
        self.assertEqual(self.last_actions,[])

    def test_original_receipt_wrongly_recovered_same_text_error_three_times(self):
        receipt=json.loads((FIX/'continuous_recovery.json').read_text(encoding='utf-8'))
        self.assertEqual(receipt['same_error_attempts'],3)
        self.assertFalse(receipt['permanent_environment_error'])


if __name__=='__main__':unittest.main()
