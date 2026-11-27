import json,unittest
from pathlib import Path
import cv2
from conversation_form_tracking import after_verified_input


class TextareaReflowTests(unittest.TestCase):
    def test_faint_source_option_keeps_same_strokes_below_old_ncc_floor(self):
        root=Path(__file__).parent/'fixtures'
        before=cv2.imread(str(root/'source_option_low_ncc_before.png'))
        after=cv2.imread(str(root/'source_option_low_ncc_after.png'))
        screen=json.loads((root/'source_option_low_ncc.json').read_text())
        result=after_verified_input(before,screen,after)
        self.assertIsNotNone(result)
        self.assertEqual(result['rows'][0]['selected'],'Human recording')

    def test_faint_unchanged_option_ink_is_not_a_new_label(self):
        root=Path(__file__).parent/'fixtures'
        before=cv2.imread(str(root/'compact_repaint_controls_before.png'))
        after=cv2.imread(str(root/'compact_repaint_controls_after.png'))
        screen=json.loads((root/'compact_repaint_controls.json').read_text())
        self.assertIsNotNone(after_verified_input(before,screen,after))
        a=screen['rows'][0]['options']['Response A'];b=screen['rows'][0]['options']['Response B']
        ax,ay,aw,ah=a;bx,by,bw,bh=b
        after[by:by+bh,bx:bx+bw]=cv2.resize(before[ay:ay+ah,ax:ax+aw],(bw,bh))
        self.assertIsNone(after_verified_input(before,screen,after))

    def setUp(self):
        root=Path(__file__).parent/'fixtures'
        self.before=cv2.imread(str(root/'textarea_reflow_controls_before.png'))
        self.after=cv2.imread(str(root/'textarea_reflow_controls_after.png'))
        self.screen=json.loads((root/'textarea_reflow_controls.json').read_text())

    def test_repainted_source_rows_rebind_after_character_counter_appears(self):
        result=after_verified_input(self.before,self.screen,self.after)
        self.assertIsNotNone(result)
        for old,new in zip(self.screen['rows'],result['rows']):
            self.assertEqual(new['label_box'][1],old['label_box'][1]+23)

    def test_changed_option_strokes_are_not_accepted_as_repaint(self):
        changed=self.after.copy()
        x,y,w,h=map(int,next(iter(self.screen['rows'][0]['options'].values())))
        changed[y+23:y+23+h,x:x+w]=255
        self.assertIsNone(after_verified_input(self.before,self.screen,changed))

    def test_duplicate_label_is_ambiguous(self):
        changed=self.after.copy()
        x,y,w,h=map(int,self.screen['rows'][0]['label_box'])
        changed[250:250+h,x:x+w]=self.before[y:y+h,x:x+w]
        self.assertIsNone(after_verified_input(self.before,self.screen,changed))
