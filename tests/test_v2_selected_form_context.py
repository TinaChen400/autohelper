import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from v2_fill import current_row
class SelectedFormContextTests(unittest.TestCase):
 def check(self,reference,expected):
  image=np.zeros((20,20,3),dtype=np.uint8)
  row={'key':'overall','options':{'Conversation A':(1,1,2,2),'Conversation B':(4,1,2,2),'Both Good':(7,1,2,2),'Both Bad':(10,1,2,2)}}
  d=SimpleNamespace(rating_lines=Mock(return_value=[]))
  with patch('v2_fill.bound_row',return_value=None),patch('rating_reader.dimensions_from_lines',return_value=[]),patch('v2_fill.fresh_form',return_value={'rows':[row]}) as reader,patch('v2_fill.refresh_selections',return_value=[row]):
   self.assertIs(current_row(d,image,reference),row)
  self.assertEqual(reader.call_args.args[2],expected)
 def test_verified_four_option_reference_carries_schema_not_geometry(self):
  self.check((None,{'key':'overall','options':dict.fromkeys('abcd')}),{'overall_only':True})
 def test_no_reference_does_not_assume_task_type(self):self.check(None,None)
 def test_other_task_reference_does_not_assume_single_overall(self):
  self.check((None,{'key':'speaker','options':dict.fromkeys('abcd')}),None)
 def test_partial_reference_does_not_assume_complete_schema(self):
  self.check((None,{'key':'overall','options':dict.fromkeys('abc')}),None)
if __name__=='__main__':unittest.main()
