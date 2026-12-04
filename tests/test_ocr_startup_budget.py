import unittest
from unittest.mock import Mock,patch
from isolated_ocr import IsolatedOCR
class OCRStartupTests(unittest.TestCase):
 def test_startup_and_inference_have_separate_bounded_budgets(self):
  context=Mock();parent=Mock();child=Mock();context.Pipe.return_value=(parent,child)
  process=context.Process.return_value;process.is_alive.return_value=True
  parent.poll.return_value=True;parent.recv.side_effect=[('ready',True),(True,['first']),(True,['second'])]
  engine=IsolatedOCR();self.addCleanup(engine.close)
  with patch('isolated_ocr.mp.get_context',return_value=context):
   self.assertEqual(engine.request('ui_lines','image'),['first'])
   self.assertEqual(engine.request('ui_lines','image'),['second'])
  budgets=[call.args[0] for call in parent.poll.call_args_list]
  self.assertEqual(budgets[0],45)
  for budget in budgets[1:]:self.assertAlmostEqual(budget,15,delta=.1)
  self.assertEqual(parent.send.call_count,2)
 def test_explicit_startup_override_is_used(self):
  context=Mock();parent=Mock();context.Pipe.return_value=(parent,Mock())
  parent.poll.return_value=True;parent.recv.side_effect=[('ready',True),(True,'ok')]
  engine=IsolatedOCR(timeout=7,startup_timeout=20);self.addCleanup(engine.close)
  with patch('isolated_ocr.mp.get_context',return_value=context):self.assertEqual(engine.request('text_rec',[]),'ok')
  budgets=[call.args[0] for call in parent.poll.call_args_list]
  self.assertEqual(budgets[0],20);self.assertAlmostEqual(budgets[1],7,delta=.1)
 def test_confirmed_ui_work_gets_capped_budget_without_consuming_response(self):
  context=Mock();parent=Mock();context.Pipe.return_value=(parent,Mock())
  parent.poll.return_value=True
  parent.recv.side_effect=[('ready',True),(None,{'phase':'ui_recognize','items':80}),(True,'done')]
  engine=IsolatedOCR();self.addCleanup(engine.close)
  with patch('isolated_ocr.mp.get_context',return_value=context):self.assertEqual(engine.request('ui_lines','image'),'done')
  budgets=[call.args[0] for call in parent.poll.call_args_list]
  self.assertAlmostEqual(budgets[-1],30,delta=.1)
 def test_progress_cannot_repeatedly_renew_the_absolute_deadline(self):
  context=Mock();parent=Mock();context.Pipe.return_value=(parent,Mock());parent.poll.return_value=True
  progress=(None,{'phase':'ui_recognize','items':80})
  parent.recv.side_effect=[('ready',True),progress,progress,(True,'done')]
  engine=IsolatedOCR();self.addCleanup(engine.close)
  with patch('isolated_ocr.mp.get_context',return_value=context),patch('isolated_ocr.time.monotonic',side_effect=[100,100,120,120,121,121]):
   self.assertEqual(engine.request('ui_lines','image'),'done')
  self.assertEqual([call.args[0] for call in parent.poll.call_args_list],[45,15,10,9])
 def test_detection_does_not_consume_recognition_allowance(self):
  context=Mock();parent=Mock();context.Pipe.return_value=(parent,Mock());parent.poll.return_value=True
  parent.recv.side_effect=[('ready',True),(None,{'phase':'ui_recognize','items':7}),(True,'done')]
  engine=IsolatedOCR();self.addCleanup(engine.close)
  with patch('isolated_ocr.mp.get_context',return_value=context),patch('isolated_ocr.time.monotonic',side_effect=[100,100,110,110]):
   self.assertEqual(engine.request('ui_lines','image'),'done')
  self.assertEqual([c.args[0] for c in parent.poll.call_args_list],[45,15,8.5])
 def test_long_lines_receive_measured_work_budget_with_same_absolute_cap(self):
  context=Mock();parent=Mock();context.Pipe.return_value=(parent,Mock());parent.poll.return_value=True
  parent.recv.side_effect=[('ready',True),(None,{'phase':'ui_recognize','items':2,'work_units':40.}),(True,'done')]
  engine=IsolatedOCR();self.addCleanup(engine.close)
  with patch('isolated_ocr.mp.get_context',return_value=context),patch('isolated_ocr.time.monotonic',side_effect=[100,100,110,110]):
   self.assertEqual(engine.request('ui_lines','image'),'done')
  self.assertEqual([c.args[0] for c in parent.poll.call_args_list],[45,15,20])
if __name__=='__main__':unittest.main()
