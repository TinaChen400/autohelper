import unittest
from types import SimpleNamespace
import cv2
import numpy as np
from player_clock_templates import teach,read


class ClockTemplatesTests(unittest.TestCase):
    def test_native_gray_timer_codec_reuses_literal_but_changed_digits_do_not(self):
        from pathlib import Path
        from player_clock_templates import same_literal_pixels
        root=Path(__file__).parent/'fixtures'
        bound=cv2.imread(str(root/'native_gray_timer_bound.png'))
        self.assertTrue(same_literal_pixels(bound,cv2.imread(str(root/'native_gray_timer_codec.png'))))
        self.assertFalse(same_literal_pixels(bound,cv2.imread(str(root/'native_gray_timer_different.png'))))

    def frame(self,text='0:00 / 1:23',control='Play A'):
        im=np.full((250,500,3),255,np.uint8)
        cv2.putText(im,'Conversation A',(20,90),cv2.FONT_HERSHEY_SIMPLEX,.5,(30,30,30),1,cv2.LINE_AA)
        cv2.putText(im,control,(20,130),cv2.FONT_HERSHEY_SIMPLEX,.5,(30,30,30),1,cv2.LINE_AA)
        cv2.putText(im,text,(110,130),cv2.FONT_HERSHEY_SIMPLEX,.5,(60,60,60),1,cv2.LINE_AA)
        return im

    def setup(self):
        f=SimpleNamespace(identity=(('prompt','123'),))
        p={'name':'A','header':(20,75,125,20),'button':(20,115,60,20),'timer':(0,83),'control':'play a'}
        q=np.array([[110,118],[214,118],[214,132],[110,132]])
        teach(f,self.frame(),p,[(q,'0:00 / 1:23',.99)])
        return f,p

    def test_known_digits_decode_new_timer_without_clock_prediction(self):
        f,p=self.setup()
        self.assertEqual(read(f,self.frame('0:12 / 1:23'),p)['timer'],(12,83))

    def test_unknown_digit_or_control_needs_fresh_read(self):
        f,p=self.setup()
        self.assertIsNone(read(f,self.frame('0:14 / 1:23'),p))
        self.assertIsNone(read(f,self.frame(control='Pause'),p))

    def test_new_question_or_moved_row_never_reuses_templates(self):
        f,p=self.setup();f.identity=(('prompt','124'),)
        self.assertIsNone(read(f,self.frame(),p))
        f,p=self.setup()
        self.assertIsNone(read(f,np.roll(self.frame(),10,axis=0),p))

    def test_changed_total_and_corrupted_character_are_rejected(self):
        f,p=self.setup()
        self.assertIsNone(read(f,self.frame('0:12 / 1:22'),p))
        im=self.frame('0:12 / 1:23');im[120,111]=0
        self.assertIsNone(read(f,im,p))

    def test_touching_zero_nine_has_unique_exact_decomposition(self):
        from player_clock_templates import decode_tile,glyphs
        from player_visual_profiles import load
        im=np.full((60,220,3),255,np.uint8)
        cv2.putText(im,'0:09 / 0:16',(10,35),cv2.FONT_HERSHEY_SIMPLEX,.45,(60,60,60),1,cv2.LINE_AA)
        atlas=load(SimpleNamespace())[0]['atlas']
        parts=glyphs(im,(0,10,100,45))
        self.assertEqual(''.join(decode_tile(t,atlas) or '?' for t in parts),'0:09/0:16')
        # An unrelated extra stroke is not a valid inter-character bridge.
        damaged=parts[2].copy();damaged[0,0]=True
        self.assertIsNone(decode_tile(damaged,atlas))

if __name__=='__main__':unittest.main()
