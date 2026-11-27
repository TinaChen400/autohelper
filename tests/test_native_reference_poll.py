import unittest
from unittest.mock import Mock,patch
import numpy as np
from conversation_auto import ConversationAuto

class NativeReferencePollTests(unittest.TestCase):
    def test_native_pause_bars_allow_actual_scaled_pixel_width(self):
        from conversation_reference import reference_rows
        image=np.full((900,2400,3),255,np.uint8)
        image[558:573,1240:1246]=30;image[558:573,1252:1258]=30
        def q(x,y,w,h):return np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
        lines=[(q(1200,500,150,20),'Speaker 2 reference',.99),
               (q(1270,555,120,20),'0:07 / 0:10',.99)]
        result=reference_rows(lines,image)['Reference2']
        self.assertEqual(result['control'],'pause')
        self.assertEqual(result['timer'],(7,10))

    def test_native_reference_reads_fresh_crop_without_whole_page_rebinding(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        image=np.zeros((200,400,3),np.uint8)
        anchor={'name':'Reference1','header':(10,10,100,20),'button':(10,60,8,12),
                'timer':(0,4),'control':'play reference1'}
        observed={**anchor,'timer':(1,4),'control':'pause'}
        flow.grab=Mock(return_value=(image,None));flow.hwnd=1;flow.mouse=Mock()
        flow.detector=Mock();flow.detector.ui_lines.return_value=[]
        flow.charge_player_supplement=Mock(side_effect=AssertionError('slow whole-page rebind'))
        flow.publish_player_observation=Mock();flow.identity=()
        with patch('player_clock_templates.read',return_value=None),\
             patch('player_timeline_state.read',return_value=None),\
             patch('conversation_auto.player_rows',return_value={}),\
             patch('conversation_reference.reference_rows',return_value={'Reference1':observed}),\
             patch('player_clock_templates.teach'):
            _,result=flow.read_player(anchor,_pixel_retry=2)
        self.assertEqual(result['timer'],(1,4))
        self.assertEqual(result['control'],'pause')
        flow.charge_player_supplement.assert_not_called()
