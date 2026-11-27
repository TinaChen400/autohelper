import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from conversation_rationale import repair_owned_tail,owned_tail_remainder
from human_mouse import HumanMouse


class OwnedTailRepairTests(unittest.TestCase):
    text="Both explain the benefits at a measured pace, then sound more serious when discussing the family's losses. The pauses suit the subject."

    def test_prefix_and_character_count_must_both_agree(self):
        self.assertEqual(owned_tail_remainder(self.text,self.text[:-2],len(self.text)-2),'t.')
        self.assertIsNone(owned_tail_remainder(self.text,self.text[:-2],None))
        self.assertIsNone(owned_tail_remainder(self.text,self.text[:-5],len(self.text)-5))
        self.assertIsNone(owned_tail_remainder(self.text,self.text[:-2].replace('benefits','risks'),len(self.text)-2))

    def test_owned_tail_is_appended_once_and_not_a_new_comment(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            image=np.zeros((300,600,3),np.uint8);identity=[['prompt','123'],['run','456']]
            result={'audio_sha256':{'A':'a','B':'b'}}
            path=Path(tmp)/'overall_rationale.json'
            path.write_text(json.dumps({'state':'typing','text':self.text,'identity':identity,**result}))
            flow=SimpleNamespace(folder=Path(tmp),identity=identity,detector=Mock(),hwnd=1,
                mouse=Mock(),grab=Mock(return_value=(image,None)),status=Mock())
            flow.mouse.click_box.side_effect=lambda *args,**kwargs:kwargs['before_press']()
            with patch('conversation_rationale.field_text',return_value=self.text[:-2]),\
                 patch('conversation_rationale.field_character_count',return_value=len(self.text)-2):
                self.assertTrue(repair_owned_tail(flow,result,self.text,(20,20,400,80),image))
                self.assertFalse(repair_owned_tail(flow,result,self.text,(20,20,400,80),image))
            flow.mouse.type_ascii.assert_called_once_with('t.',append_owned_tail=True)
            self.assertTrue(json.loads(path.read_text())['tail_repair_attempted'])

    def test_generic_short_typing_and_large_tail_are_rejected(self):
        mouse=HumanMouse.__new__(HumanMouse)
        with self.assertRaises(ValueError):mouse.type_ascii('t.')
        with self.assertRaises(ValueError):mouse.type_ascii('four',append_owned_tail=True)
