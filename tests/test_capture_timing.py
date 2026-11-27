from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np

from workflow import Workflow
from playback import Reading
from audio_lab.segment_session import progress_interval,first_progress_run


class CaptureTimingTests(unittest.TestCase):
    def test_short_first_round_uses_actual_idle_end_when_active_last_frame_is_four_of_five(self):
        from audio_lab.segment_session import transition_start_interval
        rows=json.loads((Path(__file__).parent/'fixtures'/'short_clip_observed_idle_end.json').read_text(encoding='utf-8'))
        run=[row for row in rows if row['label']=='A']
        self.assertEqual(run[-1]['readings']['A']['current'],4)
        self.assertEqual(run[-1]['readings']['A']['total'],5)
        low,high=transition_start_interval(run,rows,'A',True)
        self.assertLess(low,high)
        # A pause at 4/5 is not completion. Nor is an end delayed well beyond
        # the observed round, even if a caller sets an end flag incorrectly.
        without_end=[row for row in rows if not (row['readings']['A']['state']=='idle'
                     and row['readings']['A']['current']==5 and row['audio_seconds']>=run[0]['audio_seconds'])]
        with self.assertRaises(ValueError):transition_start_interval(run,without_end,'A',True)
        with self.assertRaises(ValueError):transition_start_interval(run,rows,'A',False)
        with self.assertRaises(ValueError):transition_start_interval(run[:-7],rows,'A',True)

    def test_delayed_video_still_requires_observed_start_end_and_dense_progress(self):
        import copy
        from audio_lab.segment_session import transition_start_interval
        rows=json.loads((Path(__file__).parent/'fixtures'/'remote_audio_video_offset.json').read_text(encoding='utf-8'))
        run=[row for row in rows if row['label']=='B']
        low,high=transition_start_interval(run,rows,'B',True)
        self.assertAlmostEqual(high,39.866)
        self.assertLess(low,high)
        with self.assertRaises(ValueError):transition_start_interval(run,rows,'B',False)
        with self.assertRaises(ValueError):transition_start_interval(run,run,'B',True)
        sparse=run[::4]
        if sparse[-1] is not run[-1]:sparse.append(run[-1])
        with self.assertRaises(ValueError):transition_start_interval(sparse,rows,'B',True)
        stalled=copy.deepcopy(run)
        for row in stalled[8:]:row['audio_seconds']+=3
        with self.assertRaises(ValueError):transition_start_interval(stalled,rows,'B',True)

    def test_measured_alignment_applies_to_entire_latest_recording_and_uses_tail_silence(self):
        import shutil
        import wave
        from audio_lab.segment_session import segment
        source=Path(__file__).resolve().parents[1]/'audio_lab'/'sessions'/'integrated_session_20261014_133539_059395'
        if not (source/'whole.wav').exists():self.skipTest('Local incident audio unavailable')
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            for name in ('whole.wav','timeline.jsonl','session.json'):shutil.copy2(source/name,folder/name)
            result=segment(folder)
            offsets=[result['estimates'][name]['measured_audiovisual_offset_seconds'] for name in ('Input','A','B')]
            self.assertTrue(all(abs(offset+.5925)<.001 for offset in offsets))
            self.assertAlmostEqual(result['bounds_seconds']['Input'][0],5.7)
            self.assertAlmostEqual(result['bounds_seconds']['B'][0],38.965)
            self.assertAlmostEqual(result['bounds_seconds']['B'][1],61.71)
            # An internal B pause at 60.67 must not replace its actual tail.
            self.assertGreater(result['bounds_seconds']['B'][1],61.6)
            with wave.open(str(folder/'whole.wav'),'rb') as audio:
                rate=audio.getframerate();channels=audio.getnchannels()
                samples=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').copy().reshape(-1,channels)
            samples[round(61.61*rate):]=10000
            with wave.open(str(folder/'whole.wav'),'wb') as audio:
                audio.setnchannels(channels);audio.setsampwidth(2);audio.setframerate(rate)
                audio.writeframes(samples.tobytes())
            with self.assertRaisesRegex(ValueError,'B 末尾证据不足'):segment(folder)
            # No recording-leading silence means no trustworthy calibration.
            shutil.copy2(source/'whole.wav',folder/'whole.wav')
            samples[:round(5.75*rate)]=10000
            with wave.open(str(folder/'whole.wav'),'wb') as audio:
                audio.setnchannels(channels);audio.setsampwidth(2);audio.setframerate(rate)
                audio.writeframes(samples.tobytes())
            with self.assertRaisesRegex(ValueError,'Input:.*声音间隙'):segment(folder)

    def test_complete_remote_progress_uses_observed_start_instead_of_exact_clock(self):
        import copy
        from audio_lab.segment_session import transition_start_interval
        rows=json.loads((Path(__file__).parent/'fixtures'/'complete_progress_remote_jitter.json').read_text(encoding='utf-8'))
        run=[row for row in rows if row['label']=='Input']
        with self.assertRaises(ValueError):progress_interval(run,'Input',end_confirmed=True)
        low,high=transition_start_interval(run,rows,'Input',True)
        self.assertAlmostEqual(low,3.444)
        self.assertAlmostEqual(high,3.975)
        with self.assertRaises(ValueError):transition_start_interval(run,rows,'Input',False)
        with self.assertRaises(ValueError):transition_start_interval(run,run,'Input',True)
        variants=[[row for row in run if row['readings']['Input']['current']<=6],
                  [row for row in run if row['readings']['Input']['current'] not in (4,5)]]
        stalled=copy.deepcopy(run)
        for row in stalled[3:]:row['audio_seconds']+=2
        variants.append(stalled)
        reversed_clock=copy.deepcopy(run);reversed_clock[12]['readings']['Input']['current']=0
        variants.append(reversed_clock)
        for damaged in variants:
            with self.subTest(length=len(damaged)):
                with self.assertRaises(ValueError):transition_start_interval(damaged,rows,'Input',True)

    def test_latest_complete_recording_passes_without_discarding_timer_samples(self):
        import shutil
        from audio_lab.segment_session import segment
        source=Path(__file__).resolve().parents[1]/'audio_lab'/'sessions'/'integrated_session_20261014_133001_092795'
        capture=source/'recovery_attempts'/'failed_1'
        if not (capture/'whole.wav').exists():self.skipTest('Local incident audio unavailable')
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            for name in ('whole.wav','timeline.jsonl'):shutil.copy2(capture/name,folder/name)
            shutil.copy2(source/'session.json',folder/'session.json')
            result=segment(folder)
            self.assertEqual(result['estimates']['Input']['excluded_stale_samples'],[])
            self.assertEqual(result['estimates']['Input']['boundary_evidence'],
                'complete_progress_and_observed_idle_to_active_transition')
            self.assertEqual(list(result['bounds_seconds']),['Input','A','B'])

            # Complete visual progress must not authorize cuts through
            # continuous sound: real quiet boundaries are still mandatory.
            import wave
            with wave.open(str(folder/'whole.wav'),'rb') as audio:
                rate=audio.getframerate();channels=audio.getnchannels();frames=audio.getnframes()
            with wave.open(str(folder/'whole.wav'),'wb') as audio:
                audio.setnchannels(channels);audio.setsampwidth(2);audio.setframerate(rate)
                audio.writeframes(np.full((frames,channels),10000,dtype='<i2').tobytes())
            with self.assertRaisesRegex(ValueError,'声音间隙'):segment(folder)

    def test_frame_timestamp_precedes_submission_monitor_processing(self):
        from integrated_app import RecordedWorkflow
        flow=object.__new__(RecordedWorkflow)
        image=np.zeros((20,30,3),np.uint8)
        flow.hwnd=1;flow.mouse=Mock();flow.grab=Mock(return_value=(image,(0,0,30,20)))
        flow.submit_monitor=Mock()
        clock=[10.0]
        flow.submit_monitor.observe_frame.side_effect=lambda *args:clock.__setitem__(0,10.8)
        with patch('assistant.u.GetAsyncKeyState',return_value=0), \
             patch('integrated_app.time.monotonic',side_effect=lambda:clock[0]):
            self.assertIs(flow.snapshot(),image)
        self.assertEqual(flow.last_capture_at,10.0)

    def test_two_separate_timer_delays_require_independent_end_and_complete_clock(self):
        import copy
        rows=json.loads((Path(__file__).parent/'fixtures'/'separate_b_timer_delays.json').read_text(encoding='utf-8'))
        run=[row for row in rows if row['label']=='B']
        with self.assertRaises(ValueError):progress_interval(run,'B')
        low,high,excluded=progress_interval(run,'B',end_confirmed=True)
        self.assertEqual([round(row['audio_seconds'],3) for row in excluded],[57.772,58.757])
        self.assertLessEqual(low,high+.25)
        variants=[run[:-5],run[12:]]
        damaged=copy.deepcopy(run)
        damaged[19]['readings']['B']['current']=8
        variants.append(damaged)
        damaged=copy.deepcopy(run)
        for row in damaged[27:]:row['readings']['B']['current']=12
        variants.append(damaged)
        for damaged in variants:
            with self.subTest(length=len(damaged)):
                with self.assertRaises(ValueError):progress_interval(damaged,'B',end_confirmed=True)

    def test_latest_different_recording_segments_all_players(self):
        import shutil
        from audio_lab.segment_session import segment
        source=Path(__file__).resolve().parents[1]/'audio_lab'/'sessions'/'integrated_session_20261014_131802_067002'
        if not (source/'whole.wav').exists():self.skipTest('Local incident audio unavailable')
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            for name in ('whole.wav','timeline.jsonl','session.json'):shutil.copy2(source/name,folder/name)
            result=segment(folder)
            self.assertEqual(list(result['bounds_seconds']),['Input','A','B'])
            for name in ('Input','A','B'):
                self.assertGreater((folder/f'{name}.wav').stat().st_size,44)
            self.assertEqual(len(result['estimates']['B']['excluded_stale_samples']),2)

    def test_reported_failed_recording_segments_all_players(self):
        import shutil
        from audio_lab.segment_session import segment
        source=Path(__file__).resolve().parents[1]/'audio_lab'/'sessions'/'integrated_session_20261014_130511_051552'
        if not (source/'whole.wav').exists():self.skipTest('Local incident audio unavailable')
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            for name in ('whole.wav','timeline.jsonl','session.json'):shutil.copy2(source/name,folder/name)
            result=segment(folder)
            self.assertEqual(list(result['bounds_seconds']),['Input','A','B'])
            for name in ('Input','A','B'):
                self.assertGreater((folder/f'{name}.wav').stat().st_size,44)
                self.assertAlmostEqual(result['bounds_seconds'][name][1]-result['bounds_seconds'][name][0],
                    result['estimates'][name]['total'],delta=1.75)

    def test_false_zeros_and_brief_stale_timer_can_be_checked_together(self):
        import copy
        rows=json.loads((Path(__file__).parent/'fixtures'/'combined_input_timer_errors.json').read_text(encoding='utf-8'))
        run,zeros=first_progress_run(rows,'Input')
        self.assertEqual(len(zeros),2)
        low,high,stale=progress_interval(run,'Input')
        self.assertEqual(len(stale),1)
        self.assertLessEqual(low,high+.25)
        # A real restart still cannot be explained as two OCR faults.
        damaged=copy.deepcopy(rows)
        index=next(i for i,r in enumerate(damaged) if r['audio_seconds']>23)
        start=damaged[index]['audio_seconds']
        for row in damaged[index:]:
            row['readings']['Input']['current']=int(row['audio_seconds']-start)
        _,excluded=first_progress_run(damaged,'Input')
        self.assertFalse(excluded)

    def test_new_frame_never_reuses_callers_initial_readings(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as directory:
            flow=object.__new__(Workflow)
            flow.known_readings={};flow.targets={};flow.directory=Path(directory);flow.detector=Mock()
            flow.snapshot=Mock(return_value=np.zeros((30,30,3),np.uint8))
            flow.check_page=Mock();flow.log=Mock();flow.preview=Mock();flow.status=Mock()
            tracker=Mock(segments={})
            tracker.observe.return_value=True
            tracker.summary.return_value='done'
            flow.tracker_type=Mock(return_value=tracker)
            old={'B':Reading('active',0,5)}
            fresh={'B':Reading('active',4,5)}
            with patch('workflow.read_players',return_value=fresh):
                flow.await_chain(('B',),old)
            self.assertIs(tracker.observe.call_args.args[0],fresh)
            self.assertIs(flow.preview.call_args.args[1],fresh)

    def test_one_stale_zero_is_recovered_from_real_trace(self):
        run=[{'audio_seconds':second,'readings':{'B':{'current':current,'total':5}}}
             for second,current in ((15.506,0),(15.928,0),(17.897,0),(20.491,4),(20.913,5))]
        low,high,excluded=progress_interval(run,'B')
        self.assertAlmostEqual(low,15.491)
        self.assertAlmostEqual(high,15.506)
        self.assertEqual(excluded[0]['audio_seconds'],17.897)

    def test_multiple_conflicts_are_not_silently_accepted(self):
        run=[{'audio_seconds':second,'readings':{'B':{'current':current,'total':5}}}
             for second,current in ((15.506,0),(15.928,0),(17.897,0),(19,0),(20.491,4),(20.913,5))]
        with self.assertRaisesRegex(ValueError,'B:'):
            progress_interval(run,'B')

    def test_single_early_digit_requires_long_complete_consensus(self):
        run=[{'audio_seconds':6.9+i*.5,'readings':{'Input':{'current':i//2,'total':19}}} for i in range(40)]
        # Use the real failure pattern: the first of four 16 readings was
        # actually 15, one second before the surrounding consistent clock.
        run[30]['readings']['Input']['current']=16
        run[31]['readings']['Input']['current']=16
        low,high,excluded=progress_interval(run,'Input')
        self.assertEqual([r['audio_seconds'] for r in excluded],[21.9])
        self.assertLessEqual(low,high+.25)
        with self.assertRaises(ValueError):progress_interval(run[20:],'Input')

    def test_short_repeated_nonzero_delay_recovers_only_with_strong_consensus(self):
        values=((55.318,0),(55.756,0),(56.193,1),(56.631,1),(57.053,2),(57.49,2),
                (57.943,3),(60.803,5),(61.225,5),(61.662,5),(62.1,7),(62.521,7),
                (63.912,9),(64.35,9),(64.787,9),(65.209,10))
        run=[{'audio_seconds':second,'readings':{'B':{'current':current,'total':10}}} for second,current in values]
        low,high,excluded=progress_interval(run,'B')
        self.assertAlmostEqual(low,54.803)
        self.assertAlmostEqual(high,54.912)
        self.assertEqual([row['audio_seconds'] for row in excluded],[61.225,61.662])
        # Removing the corroborating early values must not turn weak evidence
        # into an accepted timing correction.
        with self.assertRaises(ValueError): progress_interval(run[7:],'B')

    def test_two_adjacent_early_frames_require_95_percent_complete_consensus(self):
        rows=json.loads((Path(__file__).parent/'fixtures'/'two_early_input_frames.json').read_text(encoding='utf-8'))
        run=[row for row in rows if row['label']=='Input']
        low,high,excluded=progress_interval(run,'Input')
        self.assertEqual([round(row['audio_seconds'],3) for row in excluded],[17.834,18.318])
        self.assertLessEqual(low,high+.25)
        with self.assertRaises(ValueError):progress_interval(run[:-5],'Input')
        # A third conflicting frame exceeds the bounded correction.
        import copy
        damaged=copy.deepcopy(run)
        damaged[28]['readings']['Input']['current']=15
        with self.assertRaises(ValueError):progress_interval(damaged,'Input')

    def test_false_midplay_zeros_require_full_clock_and_nearby_recovery(self):
        import copy
        all_rows=json.loads((Path(__file__).parent/'fixtures'/'midplay_false_zeros.json').read_text(encoding='utf-8'))
        for name in ('Input','B'):
            rows=[r for r in all_rows if r['label']==name]
            run,excluded=first_progress_run(rows,name)
            self.assertEqual(len(excluded),2)
            self.assertGreaterEqual(run[-1]['readings'][name]['current'],20)
            progress_interval(run,name)
            # A true restart keeps its new clock rather than immediately
            # recovering the old progress; sustained zeros also stay rejected.
            first=next(i for i in range(1,len(rows)) if rows[i]['readings'][name]['current']<rows[i-1]['readings'][name]['current'])
            for mode in ('restart','three_zeros','missing_end','low_consensus'):
                damaged=copy.deepcopy(rows)
                if mode=='restart':
                    for r in damaged[first:]:r['readings'][name]['current']=max(0,int(r['audio_seconds']-damaged[first]['audio_seconds']))
                elif mode=='three_zeros':damaged[first+2]['readings'][name]['current']=0
                elif mode=='missing_end':damaged=damaged[:-12]
                else:damaged=damaged[:first+4]
                short,excluded=first_progress_run(damaged,name)
                with self.subTest(name=name,mode=mode):
                    self.assertFalse(excluded)
                    self.assertEqual(len(short),first)

    def test_short_complete_recording_recovers_bounded_false_zeros(self):
        rows=json.loads((Path(__file__).parent/'fixtures'/'short_midplay_false_zeros.json').read_text(encoding='utf-8'))
        rows=[r for r in rows if r['label']=='Input']
        self.assertLess(len(rows),40)
        run,excluded=first_progress_run(rows,'Input')
        self.assertEqual(len(excluded),2)
        self.assertEqual(run[-1]['readings']['Input']['current'],14)
        progress_interval(run,'Input')

    def test_early_terminal_digit_needs_independent_end_and_later_clock(self):
        import copy
        rows=json.loads((Path(__file__).parent/'fixtures'/'early_terminal_input_frames.json').read_text(encoding='utf-8'))
        run=[row for row in rows if row['label']=='Input' and row['readings']['Input']['current'] is not None]
        with self.assertRaises(ValueError):progress_interval(run,'Input')
        low,high,excluded=progress_interval(run,'Input',end_confirmed=True)
        self.assertEqual([round(row['audio_seconds'],3) for row in excluded],[29.381,29.647])
        self.assertAlmostEqual(low,3.975)
        self.assertAlmostEqual(high,3.99)
        # No later corroborating samples, a short trace, sustained bad clock,
        # and a third conflicting terminal sample must remain unaccepted.
        variants=[run[:-3],run[-15:]]
        for index in (45,46):
            damaged=copy.deepcopy(run)
            damaged[index]['readings']['Input']['current']=26
            variants.append(damaged)
        for damaged in variants:
            with self.subTest(length=len(damaged)):
                with self.assertRaises(ValueError):
                    progress_interval(damaged,'Input',end_confirmed=True)


if __name__=='__main__': unittest.main()
