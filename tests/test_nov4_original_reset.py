"""Original failed B observations plus a virtual continuation; no native input."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock,patch
import numpy as np
from conversation_auto import ConversationAuto


class OriginalStalledResetTests(unittest.TestCase):
    def test_stop_during_zero_check_does_not_trigger_fallback_playback(self):
        from human_mouse import Cancelled
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.mouse=Mock();flow.status=Mock()
        image=np.zeros((200,400,3),np.uint8)
        p={'name':'B','timer':(7,48),'control':'resume','header':(10,10,100,20),'button':(10,80,50,20)}
        flow.read_player=Mock(return_value=(image,p))
        flow.mouse.click_box.side_effect=lambda box,shape,before_press:before_press()
        flow.mouse.wait_observation.side_effect=Cancelled('manual stop')
        flow.click_player=Mock()
        with patch('conversation_listening.timeline_box',return_value=(10,40,300,20)):
            with self.assertRaises(Cancelled):flow.reset_for_recording(image,p)
        flow.click_player.assert_not_called()

    def test_recorded_seven_second_stall_recovers_without_abandoning_run(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/nov4_stalled_b_reset.json').read_text())
        original=fixture['observed_stalled_readings']
        self.assertGreaterEqual(len(original),12)
        self.assertTrue(all(r['current']==7 and r['total']==48 and r['control']=='resume' for r in original))
        image=np.zeros((200,400,3),np.uint8)
        def player(current,control):
            return {'name':'B','timer':(current,48),'control':control,
                    'header':(10,10,100,20),'button':(10,80,50,20)}
        readings=[player(7,'resume') for _ in range(14)]+[player(n,'pause') for n in range(7,49)]
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.mouse=Mock();flow.status=Mock();flow.send=Mock()
        clock=[100.]
        def read(anchor):clock[0]+=1;return None,readings.pop(0)
        flow.read_player=Mock(side_effect=read)
        flow.mouse.click_box.side_effect=lambda box,shape,before_press:before_press()
        flow.click_player=Mock(side_effect=lambda im,p,before_press:before_press())
        flow.find=Mock(side_effect=[(image,player(7,'resume')),(image,player(48,'play b'))])
        with patch('conversation_listening.timeline_box',return_value=(10,40,300,20)), \
                patch('conversation_auto.time.monotonic',side_effect=lambda:clock[0]):
            _,result=flow.reset_for_recording(image,player(7,'resume'))
        self.assertEqual(result['timer'],(48,48))
        self.assertEqual(readings,[])
        flow.mouse.click_box.assert_called_once()
        flow.click_player.assert_called_once()
        # No complete-recording claim is made from the original partial trace.
        self.assertFalse(hasattr(flow,'capture'))


if __name__=='__main__':unittest.main()
