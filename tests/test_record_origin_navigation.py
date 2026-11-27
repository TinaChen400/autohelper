import unittest
from unittest.mock import Mock
import numpy as np
from conversation_auto import ConversationAuto

class OriginNavigationTests(unittest.TestCase):
    def test_sibling_navigation_finishes_before_zeroing_and_recorder_start(self):
        flow=ConversationAuto.__new__(ConversationAuto);order=[]
        image=np.zeros((20,20,3),np.uint8)
        player={'name':'B','timer':(4,77),'control':'resume'}
        zero={**player,'timer':(0,77)}
        flow.durations={};flow.status=Mock();flow.try_partial_record=Mock(return_value=False)
        flow.pause_other_player=lambda n:order.append('pause_sibling')
        def find(n):order.append('find');return image,player
        flow.find=find
        def reset(*args):order.append('zero');return image,zero
        flow.reset_for_recording=reset
        flow.start_capture=lambda *args,**kwargs:order.append('start_capture')
        flow.read_player=lambda p:(image,zero)
        flow.start_with_origin_recovery=lambda *args:{**zero,'control':'pause'}
        flow.wait_end=Mock(return_value=[]);flow.finish_capture=Mock()
        flow.record('B')
        self.assertEqual(order,['pause_sibling','find','zero','start_capture'])
        flow.finish_capture.assert_called_once()
