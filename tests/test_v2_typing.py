import random,unittest
import threading
from types import SimpleNamespace
from unittest.mock import Mock,patch
from human_mouse import english_typing_plan
from v2_typing import plan,bind

class NaturalTypingTests(unittest.TestCase):
 def replay(self,text,seed,interrupt=False,replace=False):
  import human_mouse
  mouse=human_mouse.HumanMouse.__new__(human_mouse.HumanMouse)
  mouse.rng=random.Random(seed);mouse.gaze_lock=threading.RLock();mouse.event=Mock()
  mouse.event.wait.return_value=False;mouse.check_context=Mock();mouse.check_observation=Mock(return_value=False)
  mouse.interference_count=0;mouse.atomic_key_input=True;bind(mouse)
  output=[];keys=[]
  def press(key,*args,**kwargs):
   keys.append(key)
   if key==8:
    self.assertTrue(output);output.pop()
   else:output.append(chr(key))
   if interrupt and 65<=key<=90 and key not in (65,66):mouse.interference_count+=1
  user=Mock();user.GetAsyncKeyState.return_value=0;user.GetKeyState.return_value=0
  user.VkKeyScanW.side_effect=lambda code:code
  with patch.object(human_mouse,'u',user),patch('v2_keyboard.press',side_effect=press):
   try:mouse.type_ascii(text,replace_owned_text=replace)
   except human_mouse.Cancelled:
    if not interrupt:raise
  return ''.join(output),keys,sum(c.args[0] for c in mouse.event.wait.call_args_list)
 def test_owned_text_replacement_never_adds_deliberate_typos(self):
  text="B sounds a little hesitant when moving on to a solution, so I'd pick conversation A."
  for seed in range(30):
   actual,keys,_=self.replay(text,seed,replace=True)
   self.assertEqual(actual,text);self.assertNotIn(8,keys)
 def test_complete_production_key_loop_always_restores_exact_text(self):
  text="B sounds a little hesitant when moving on to a solution, so I'd pick conversation A."
  corrections=[]
  for seed in range(100):
   actual,keys,_=self.replay(text,seed)
   self.assertEqual(actual,text);self.assertLessEqual(keys.count(8),2);corrections.append(keys.count(8))
  self.assertIn(0,corrections);self.assertTrue(any(corrections))
 def test_takeover_after_wrong_letter_never_sends_backspace(self):
  for seed in range(100):
   actual,keys,_=self.replay("B sounds a little hesitant when moving on to a solution.",seed,True)
   if actual!="B sounds a little hesitant when moving on to a solution.":
    self.assertNotIn(8,keys);break
  else:self.fail('No interrupted correction exercised')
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
