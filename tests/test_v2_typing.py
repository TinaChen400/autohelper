import random,unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from human_mouse import english_typing_plan
from v2_typing import plan,bind

class NaturalTypingTests(unittest.TestCase):
 def test_varied_word_and_punctuation_pace_without_instant_burst(self):
  text="A pauses between ideas, while B rushes the last sentence."
  lead,steps=plan(text,random.Random(42))
  self.assertEqual(len(steps),len(text));self.assertGreater(lead,.1)
  self.assertTrue(all(after>=.08 for _,after in steps))
  self.assertGreater(steps[-1][1],.35)
  self.assertGreater(len({round(a,3) for _,a in steps}),10)
 def test_real_167_character_reason_has_bounded_human_pace_across_seeds(self):
  text="A's deliberate pacing and emphasis on financial details better fit the gravity of the budget discussion, while B's quicker pace feels less weighted by the constraints."
  for seed in range(30):
   lead,steps=plan(text,random.Random(seed));natural=lead+sum(a+.008 for _,a in steps)
   oldlead,old=english_typing_plan(text,random.Random(seed));previous=oldlead+sum(a+.36 for _,a in old)
   self.assertTrue(18<natural<40);self.assertLess(natural,previous*.5)
 def test_bind_is_per_mouse_and_does_not_enable_fixed_quick_typing(self):
  one=SimpleNamespace();two=SimpleNamespace();bind(one)
  self.assertIs(one.reason_typing_plan,plan);self.assertFalse(hasattr(two,'reason_typing_plan'))
  self.assertEqual(one.atomic_release_repeats,1);self.assertEqual(one.atomic_release_interval,.008)
  self.assertFalse(getattr(one,'fast_reason_typing',False))
 def test_atomic_transaction_plus_one_release_never_repeats_character_down(self):
  import v2_keyboard
  user=Mock();user.MapVirtualKeyW.return_value=30;user.SendInput.side_effect=lambda n,*a:n
  with patch.object(v2_keyboard.C.windll,'user32',user),patch.object(v2_keyboard.time,'sleep') as pause:
   v2_keyboard.press(65,True,release_repeats=1,release_interval=.008)
  self.assertEqual(user.SendInput.call_count,1);self.assertEqual(user.SendInput.call_args.args[0],4)
  self.assertEqual(user.keybd_event.call_count,2);pause.assert_called_once_with(.008)
  self.assertTrue(all(c.args[2]==2 for c in user.keybd_event.call_args_list))
