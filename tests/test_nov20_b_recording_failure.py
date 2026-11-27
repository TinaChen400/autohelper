"""Original B failure evidence + production recording/origin recovery, virtual input."""
import hashlib,json,unittest,wave
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from conversation_auto import ConversationAuto,PlaybackOriginMissed

FIXTURE=Path(__file__).parent/'fixtures/nov20_b_recording_failure'

class RecordedBFailureTests(unittest.TestCase):
    def setUp(self):
        self.proof=json.loads((FIXTURE/'manifest.json').read_text(encoding='utf-8'))

    def test_original_screenshot_audio_and_trace_are_intact_and_partial_b_is_not_complete(self):
        for row in self.proof['files']:
            self.assertEqual(hashlib.sha256((FIXTURE/row['path']).read_bytes()).hexdigest(),row['sha256'])
        rows=self.proof['recorded_b_readings']
        self.assertTrue(any(r['current']==0 and r['control']=='resume' for r in rows))
        self.assertEqual((rows[-1]['current'],rows[-1]['total'],rows[-1]['control']),(18,77,'pause'))
        with wave.open(str(FIXTURE/'capture_B_retry_1/whole.wav'),'rb') as wav:
            self.assertLess(wav.getnframes()/wav.getframerate(),77)
        self.assertFalse((FIXTURE/'B.wav').exists())

    def flow(self):
        image=np.zeros((20,20,3),np.uint8)
        def player(row):return {'name':'B','timer':(row['current'],row['total']),'control':row['control']}
        rows=self.proof['recorded_b_readings']
        paused=player(next(r for r in rows if r['current']==33 and r['control']=='resume'))
        zero=player(next(r for r in rows if r['current']==0 and r['control']=='resume'))
        late=player(rows[-1])
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.durations={};flow.status=Mock();flow.try_partial_record=Mock(return_value=False)
        flow.pause_other_player=Mock();flow.start_capture=Mock();flow.stop_capture=Mock()
        flow.mouse=Mock();flow.finish_capture=Mock()
        flow.find=Mock(side_effect=[(image,p) for p in (paused,late,late)])
        flow.reset_for_recording=Mock(return_value=(image,zero))
        # Original late frames trigger the actual origin checks. Only the
        # subsequent successful start/end below are virtual recovery frames.
        origin={**zero,'timer':(1,77),'control':'pause'}
        flow.read_player=Mock(side_effect=[(image,p) for p in (paused,late,late,zero,zero,origin)])
        flow.click_player=Mock(side_effect=lambda image,p,before_press:before_press())
        flow.wait_end=Mock(return_value=[{'monotonic':999.,'current':77,'total':77,'control':'play b'}])
        return flow,image,zero,late

    def test_restart_race_reaches_real_b_origin_recovery_and_preserves_a(self):
        before=hashlib.sha256((FIXTURE/'A.wav').read_bytes()).hexdigest()
        flow,_,_,_=self.flow()
        flow.record('B')
        self.assertEqual(flow.start_capture.call_args_list[0].args,('B',))
        self.assertEqual(flow.start_capture.call_args_list[1].kwargs,{'revision':1})
        self.assertEqual(flow.start_capture.call_args_list[2].kwargs,{'revision':'origin_1'})
        flow.pause_other_player.assert_called_once_with('B')
        self.assertTrue(all(c.args==('B',) for c in flow.find.call_args_list))
        self.assertEqual(flow.stop_capture.call_count,2)
        self.assertEqual(flow.recording_press_origin['current'],0)
        flow.finish_capture.assert_called_once()
        self.assertEqual(flow.finish_capture.call_args.args[:2],('B',77))
        self.assertEqual(hashlib.sha256((FIXTURE/'A.wav').read_bytes()).hexdigest(),before)

    def test_repeated_late_origin_remains_bounded_and_never_finishes_partial_audio(self):
        flow,image,zero,late=self.flow()
        flow.find=Mock(return_value=(image,late))
        flow.start_recording_player=Mock(side_effect=PlaybackOriginMissed('recorded late B origin'))
        with self.assertRaises(PlaybackOriginMissed):flow.start_with_origin_recovery(image,zero,77)
        self.assertEqual(flow.start_recording_player.call_count,3)
        self.assertEqual(flow.start_capture.call_count,2)
        flow.finish_capture.assert_not_called()
