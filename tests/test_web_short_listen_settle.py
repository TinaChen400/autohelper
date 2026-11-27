import threading,unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from conversation_auto import ConversationAuto,AnalysisResultReady
from conversation_replay import ReplayDriver

class WebShortListenSettleTests(unittest.TestCase):
    def flow(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.analysis_process=Mock();flow.analysis_process.poll.return_value=0
        flow.rationale_short_listening=True;flow.replay_interrupted=False
        flow.replay_revision=0;flow.mouse=Mock(interference_count=0)
        flow.event=threading.Event();flow.hwnd=1
        flow.grab=Mock(return_value=(np.zeros((20,20,3),np.uint8),None))
        flow.click_player=Mock(side_effect=lambda image,player,before_press:before_press())
        flow.status=Mock();flow.background_listening=True
        flow.save_replay_progress=Mock()
        return flow

    def test_ready_result_allows_verified_pause_but_never_new_play(self):
        flow=self.flow();driver=ReplayDriver(flow,[])
        paused={'name':'A','timer':(4,30),'control':'resume'}
        playing={**paused,'control':'pause'}
        driver.active={'anchor':playing};flow.replay_driver=driver
        with self.assertRaises(AnalysisResultReady):flow.guard_replay_action()
        with patch('player_timeline_state.read',side_effect=[playing,playing,paused]):
            flow.finish_replays(0)
        flow.click_player.assert_called_once()
        self.assertEqual(flow.click_player.call_args.args[1]['control'],'pause')
        self.assertFalse(driver.pending)
        self.assertFalse(flow.replay_settling)
        with self.assertRaises(AnalysisResultReady):flow.guard_replay_action()

    def test_failed_pause_keeps_active_state_and_blocks_fill_transition(self):
        flow=self.flow();driver=ReplayDriver(flow,[])
        playing={'name':'B','timer':(4,30),'control':'pause'}
        driver.active={'anchor':playing};flow.replay_driver=driver
        with patch('player_timeline_state.read',return_value=playing):
            with self.assertRaisesRegex(RuntimeError,'未继续填选'):flow.finish_replays(0)
        self.assertIsNotNone(driver.active)
        self.assertFalse(flow.replay_settling)

    def test_A_completion_also_pauses_automatic_B_before_filling(self):
        flow=self.flow();driver=ReplayDriver(flow,[])
        ended={'name':'A','timer':(30,30),'control':'play a'}
        b={'name':'B','timer':(1,30),'control':'pause'}
        flow.player_pixel_cache={'B':{'player':b}}
        driver.active={'anchor':ended};flow.replay_driver=driver
        with patch('player_timeline_state.read',side_effect=[ended,b,b,{**b,'control':'resume'}]):
            flow.finish_replays(0)
        self.assertFalse(driver.pending)
        self.assertEqual(flow.click_player.call_args.args[1]['name'],'B')

if __name__=='__main__':unittest.main()
