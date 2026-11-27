"""Preserve the actual online B retry rejection without desktop input."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np
import cv2
from conversation_auto import ConversationAuto

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/conversation_auto/20261127_162438_777756'

class LiveBRetryFailureTests(unittest.TestCase):
    def test_saved_native_frame_rechecks_B_without_layout_recovery(self):
        from vision import Detector
        from conversation_auto import player_rows
        from player_pixel_cache import remember
        image=cv2.imread(str(RUN/'player_supplement_limit_B.png'))
        detector=Detector()
        lines=detector.ui_lines(image,max_aspect=24)
        player=player_rows(lines,image)['B']
        self.assertEqual((player['timer'],player['control']),((0,78),'resume'))
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.identity=(('prompt','15098813'),('run','31462'))
        flow.grab=Mock(return_value=(image,None));flow.hwnd=1;flow.mouse=Mock()
        flow.publish_player_observation=Mock();flow.recover_player_layout=Mock(side_effect=AssertionError('Layout recovery'))
        remember(flow,image,player,state_verified=True)
        _,fresh=flow.read_player(player)
        self.assertEqual((fresh['timer'],fresh['control']),((0,78),'resume'))
        flow.recover_player_layout.assert_not_called()

    def recorded_states(self):
        rows=[json.loads(line) for line in (RUN/'playback_journal.jsonl').read_text(encoding='utf-8').splitlines()]
        b=[r for r in rows if r['player']=='B']
        def player(row):return {'name':'B','timer':(row['current'],row['total']),'control':row['control']}
        return (player(next(r for r in b if r['current']==2 and r['control']=='pause')),
                player(next(r for r in b if r['current']==0 and r['control']=='resume')))

    def flow(self):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.durations={};flow.status=Mock();flow.pause_other_player=Mock()
        flow.try_partial_record=Mock(return_value=False);flow.find=Mock(side_effect=AssertionError('Unexpected whole-page find'))
        flow.stop_capture=Mock();flow.start_capture=Mock();flow.finish_capture=Mock()
        flow.wait_end=Mock(return_value=[{'current':78,'total':78,'control':'play b'}])
        flow.start_with_origin_recovery=Mock(return_value={'name':'B','timer':(1,78),'control':'pause'})
        return flow

    def test_autoplay_detected_before_recording_uses_saved_zero_anchor(self):
        late,zero=self.recorded_states();image=np.zeros((10,10,3),np.uint8)
        flow=self.flow();actions=[]
        flow.read_player=Mock(side_effect=[(image,late),(image,zero)])
        flow.reset_for_recording=Mock(side_effect=lambda *a:(actions.append('reset') or (image,zero)))
        flow.start_capture.side_effect=lambda *a,**k:actions.append('capture')
        with patch('conversation_fast_start.locate_successor',return_value=(image,{**zero,'control':'play b'})):
            flow.record('B')
        self.assertEqual(actions,['reset','capture'])
        flow.start_capture.assert_called_once_with('B')
        flow.stop_capture.assert_not_called();flow.find.assert_not_called()
        flow.finish_capture.assert_called_once()

    def test_device_start_race_rechecks_zero_row_without_navigation(self):
        late,zero=self.recorded_states();image=np.zeros((10,10,3),np.uint8)
        flow=self.flow();actions=[]
        flow.read_player=Mock(side_effect=[(image,zero),(image,late),(image,zero)])
        flow.reset_for_recording=Mock(return_value=(image,zero))
        flow.start_capture.side_effect=lambda *a,**k:actions.append(k.get('revision',0))
        with patch('conversation_fast_start.locate_successor',return_value=(image,zero)):
            flow.record('B')
        self.assertEqual(actions,[0,1])
        flow.find.assert_not_called()
        flow.start_with_origin_recovery.assert_called_once_with(image,zero,78)
        flow.finish_capture.assert_called_once()

    def test_actual_retry_cannot_be_accepted_as_complete_B(self):
        capture=RUN/'capture_B_retry_1'
        self.assertTrue((capture/'whole.wav').exists(),'Required live counterexample is missing')
        status=json.loads((capture/'capture_status.json').read_text())
        self.assertEqual(status['seconds'],113.5)
        flow=SimpleNamespace(current_capture_folder=capture,folder=RUN,stop_capture=lambda:None)
        with self.assertRaisesRegex(RuntimeError,'录音长度与页面完整播放证据不符'):
            ConversationAuto.finish_capture(flow,'B',78,[])
        self.assertFalse((RUN/'B.wav').exists())

if __name__=='__main__':unittest.main()
