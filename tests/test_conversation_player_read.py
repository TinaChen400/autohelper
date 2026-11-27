import sys,unittest,tempfile
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
from conversation_auto import ConversationAuto, player_rows

def rows(dx=0):
 def r(t,x,y,w,h): return (np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]]),t,.99)
 return [r('Conversation A',100,100,125,24),r('Pause',110+dx,190,45,20),r('0:02 / 1:25',165+dx,190,90,20)]
class Tests(unittest.TestCase):
 def test_cursor_obscured_read_gets_fresh_local_retry_before_layout_cap(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d);f.detector.ui_lines.side_effect=[[],[],[],rows()]
   f.park_player_pointer=Mock()
   f.charge_player_supplement=Mock(side_effect=RuntimeError('layout cap reached'))
   _,p=f.read_player({'name':'A','header':(100,100,125,24),'button':(110,190,45,20)})
   self.assertEqual(p['timer'],(2,85));f.park_player_pointer.assert_called_once()
   f.charge_player_supplement.assert_not_called();f.mouse.click_box.assert_not_called()
 def test_full_frame_read_precedes_exhausted_layout_recovery(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d);f.detector.ui_lines.side_effect=[[],rows()]
   f.charge_player_supplement=Mock(side_effect=RuntimeError('layout cap reached'))
   _,p=f.read_player({'name':'A','header':(100,100,125,24),'button':(110,190,45,20)})
   self.assertEqual(p['timer'],(2,85))
   f.charge_player_supplement.assert_not_called();f.mouse.click_box.assert_not_called()
 def test_one_missing_remote_frame_is_reobserved_without_input(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d);f.detector.ui_lines.side_effect=[[],[],[],rows()]
   _,p=f.read_player({'name':'A','header':(100,100,125,24),'button':(110,190,45,20)})
   self.assertEqual(p['timer'],(2,85));self.assertEqual(f.grab.call_count,6)
   self.assertEqual(f.detector.ui_lines.call_count,4)  # Fresh pixel waits add no OCR calls.
   f.mouse.click_box.assert_not_called();f.mouse.wait_observation.assert_any_call(.15)
 def test_transient_pixels_recover_without_spending_supplement_ocr(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d);p={'name':'A','header':(100,100,125,24),'button':(110,190,45,20),'control':'play a','timer':(85,85)}
   with patch('player_clock_templates.read',return_value=None),patch('player_timeline_state.read',side_effect=[None,p]):
    self.assertEqual(f.read_player(p)[1]['timer'],(85,85))
   self.assertEqual(f.grab.call_count,2);f.detector.ui_lines.assert_not_called()
   f.mouse.click_box.assert_not_called()
 def test_completed_dark_play_label_is_reread_from_current_pixels(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d);live=rows();q,_,s=live[2];live[2]=(q,'1:25 / 1:25',s)
   missing=[live[0],live[2]]
   q,_,s=live[1]
   label=((q-[98,180])*3,'Play A',s)
   f.detector.ui_lines.side_effect=[[],missing,[label]]
   _,p=f.read_player({'name':'A','header':(100,100,125,24),'button':(110,190,45,20)})
   self.assertEqual(p['control'],'play a');self.assertEqual(p['timer'],(85,85))
 def test_playback_pointer_does_not_cover_required_header(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d);image=np.zeros((850,1453,3),np.uint8)
   player={'name':'A','header':(370,120,125,24),'button':(375,190,45,20)}
   f.click_player(image,player)
   point=f.mouse.move.call_args.args[0]
   self.assertGreater(point[0],player['header'][0]+player['header'][2]+100)
   target=f.mouse.click_box.call_args.args[0]
   self.assertGreaterEqual(target[1],player['button'][1]+player['button'][3]-1)
   self.assertEqual(target[3],1)
 def flow(self,directory):
  f=ConversationAuto.__new__(ConversationAuto);f.hwnd=1;f.folder=Path(directory)
  f.grab=Mock(return_value=(np.zeros((500,700,3),dtype=np.uint8),None));f.mouse=Mock();f.detector=Mock()
  return f
 def test_enlarged_crop_maps_back(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d);f.detector.ui_lines.return_value=[((q-[90,94])*2,t,s) for q,t,s in rows()]
   _,p=f.read_player({'name':'A','header':(100,100,125,24),'button':(110,190,45,20)})
   self.assertEqual(p['timer'],(2,85));self.assertEqual(p['button'],(110,190,45,20));f.mouse.check_context.assert_called_once_with(require_focus=False)
 def test_missing_crop_uses_same_frame(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d);f.detector.ui_lines.side_effect=[[],rows()]
   self.assertEqual(f.read_player({'name':'A','header':(100,100,125,24),'button':(110,190,45,20)})[1]['timer'],(2,85))
 def test_live_pause_glyph_and_changed_text_height(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d)
   live=rows();q,t,c=live[1];q=q.copy();q[2:,1]+=11
   live[1]=(q,'Payse',c)
   f.detector.ui_lines.side_effect=[[],live]
   _,p=f.read_player({'name':'A','header':(100,100,125,24),'button':(110,190,45,20)})
   self.assertEqual(p['control'],'pause');self.assertEqual(p['timer'],(2,85))
 def test_page_scroll_uses_outer_gutter(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d);image=np.zeros((850,1453,3),dtype=np.uint8)
   f.scroll_page(image,down=True,notches=3)
   call=f.mouse.scroll.call_args
   self.assertGreater(call.kwargs['point'][0],1126)
   self.assertEqual(call.kwargs['notches'],3)
 def test_changed_position_still_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.flow(d);f.detector.ui_lines.side_effect=[[],rows(20)]
   with self.assertRaises(RuntimeError):f.read_player({'name':'A','header':(100,100,125,24),'button':(110,190,45,20)})
   self.assertTrue((Path(d)/'player_read_failure.json').exists())
if __name__ == '__main__': unittest.main()
