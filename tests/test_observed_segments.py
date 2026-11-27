"""First-round behavior across independent durations, delivery delays and OCR gaps."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from audio_lab.segment_session import segment
from audio_lab.observed_segments import VERSION,player_window

ROOT=Path(__file__).resolve().parents[1]


def capture(folder,order,durations,lag=0,missing_timers=False,gap=.12):
    rate=8000;starts=[];position=1.0
    for duration in durations:starts.append(position);position+=duration+gap
    samples=np.zeros(round((position+max(0,lag)+1)*rate),dtype='<i2')
    for index,(start,duration) in enumerate(zip(starts,durations)):
        count=round(duration*rate)
        samples[round(start*rate):round(start*rate)+count]=(np.sin(np.arange(count)*(.13+index*.07))*10000).astype('<i2')
    with wave.open(str(folder/'whole.wav'),'wb') as audio:
        audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(rate);audio.writeframes(samples.tobytes())
    rows=[]
    def row(at,index=None,elapsed=0):
        readings={}
        for j,(name,duration) in enumerate(zip(order,durations)):
            ended=at>=starts[j]+duration+lag
            current=duration if ended else 0
            state='idle'
            total=duration
            if j==index:
                state='active';current=min(duration-1,int(elapsed))
                if missing_timers and elapsed>=.5:current=None;total=None
            readings[name]={'state':state,'current':current,'total':total}
        rows.append({'audio_seconds':at,'label':order[index] if index is not None else 'idle','readings':readings})
    row(starts[0]+lag-.25)
    for index,(start,duration) in enumerate(zip(starts,durations)):
        for elapsed in np.arange(0,duration,.25):row(float(start+lag+elapsed),index,float(elapsed))
        row(start+duration+lag)
    row(position+lag+.25);row(position+lag+.5)
    rows.sort(key=lambda item:item['audio_seconds'])
    (folder/'timeline.jsonl').write_text('\n'.join(json.dumps(item) for item in rows),encoding='utf-8')
    (folder/'session.json').write_text(json.dumps({'player_order':order,'segmentation_version':VERSION}),encoding='utf-8')
    return rows


class ObservedSegmentsTests(unittest.TestCase):
    def test_nov24_ab_only_late_false_zero_keeps_measured_origin(self):
        path=Path(__file__).parent/'fixtures/nov24_ab_only_false_origin_zero.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        window=player_window(rows,'A','B')
        self.assertEqual(window['total'],15)
        self.assertEqual(window['start_evidence'],'stopped_transition_and_progress_clock')
        self.assertEqual(window['timer_anomalies'][0]['current'],0)
        self.assertEqual(player_window(rows,'B')['total'],13)
        # A shifted clock really does indicate a missing beginning.
        shifted=json.loads(json.dumps(rows))
        for row in shifted:
            reading=row['readings']['A']
            if reading['state']=='active' and reading['current'] is not None:
                reading['current']=max(0,reading['current']-3)
        with self.assertRaises(ValueError):player_window(shifted,'A','B')

    def test_real_autoplay_origin_survives_repeated_stale_five_second_digit(self):
        path=Path(__file__).parent/'fixtures'/'nov21_autoplay_origin_timeline.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        window=player_window(rows,'A','B')
        self.assertEqual(window['total'],30)
        self.assertEqual(window['start_evidence'],'stopped_transition_and_progress_clock')
        self.assertAlmostEqual(window['start_interval'][0],27.116)
        # A genuinely delayed start must still fail the origin check.
        for row in rows:
            value=row['readings'].get('A',{})
            if value.get('state')=='active' and value.get('current') is not None:
                value['current']=max(0,value['current']-3)
        with self.assertRaises(ValueError):player_window(rows,'A','B')

    def test_duplicate_origin_samples_do_not_replace_progress_for_three_seconds(self):
        def row(at,state,current):
            return {'audio_seconds':at,'readings':{'B':{'state':state,'current':current,'total':3}}}
        rows=[row(0,'idle',3),row(.3,'active',0),row(.55,'active',0),
              row(3.4,'idle',3),row(3.65,'idle',3)]
        end={'audio_seconds':3.65,'readings':{'B':{'state':'idle','current':3,'total':3}}}
        with self.assertRaises(ValueError):player_window(rows,'B',end_confirmation=end)
        with self.assertRaises(ValueError):player_window(rows,'B')
        partial=json.loads(json.dumps(rows))
        for value in partial:
            if value['readings']['B']['state']=='active':value['readings']['B']['current']=1
        with self.assertRaises(ValueError):player_window(partial,'B',end_confirmation=end)

    def test_three_second_autoplay_reset_from_previous_completed_position(self):
        rows=[json.loads(line) for line in (Path(__file__).parent/'fixtures/oct30_three_second_transition.jsonl').read_text(encoding='utf-8').splitlines()]
        end={'readings':{'A':{'state':'idle','current':3,'total':3}}}
        result=player_window(rows,'A','B',end_confirmation=end)
        self.assertEqual(result['sampling_evidence'],'sparse_short_transition_and_saved_end')
        # A previous completion cannot stand in for a fresh reset to zero.
        import copy
        partial=copy.deepcopy(rows)
        first=next(row for row in partial if row['readings']['A']['state']=='active')
        first['readings']['A']['current']=1
        with self.assertRaises(ValueError):player_window(partial,'A','B',end_confirmation=end)

    def test_one_second_first_active_at_total_does_not_require_a_reset(self):
        def row(at,state,current):
            return {'audio_seconds':at,'readings':{'B':{'state':state,'current':current,'total':1}}}
        rows=[row(0,'idle',0),row(.9,'active',1),row(1.1,'idle',1),row(1.3,'idle',1)]
        confirmation={'audio_seconds':1.3,'readings':{'B':{'state':'idle','current':1,'total':1}}}
        result=player_window(rows,'B',end_confirmation=confirmation)
        self.assertEqual(result['total'],1)
        self.assertEqual(result['numeric_samples'],1)

    def test_actual_oct30_patel_short_recording_replays_without_changing_source(self):
        source=ROOT/'audio_lab/sessions/integrated_session_20261030_134702_575353'
        if not (source/'whole.wav').exists():self.skipTest('Local incident recording unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name in ('whole.wav','timeline.jsonl','session.json','capture_status.json',
                         'end_frame_confirmation.json','capture_end_frame.png','origin_page.png'):
                if (source/name).exists():shutil.copy2(source/name,folder/name)
            result=segment(folder)
            self.assertEqual(result['player_order'],['Input','A','B'])
            self.assertEqual(result['estimates']['B']['total'],1)
            self.assertEqual(result['estimates']['B']['numeric_samples'],1)
            self.assertTrue(all((folder/(n+'.wav')).exists() for n in ('Input','A','B')))

    def test_oct28_unknown_zero_then_missing_digits_keeps_complete_recording(self):
        source=ROOT/'audio_lab/sessions/integrated_session_20261028_220024_760043'
        rows=[json.loads(line) for line in (ROOT/'tests/fixtures/oct28_unknown_zero_origin.jsonl').read_text().splitlines()]
        window=player_window(rows,'A','B')
        self.assertEqual(window['start_evidence'],'literal_zero_and_progress_clock')
        self.assertEqual(window['total'],38)
        for corrupt in ('no_zero','stale_zero','wrong_clock','competing_audio'):
            bad=json.loads(json.dumps(rows))
            if corrupt=='no_zero':bad[0]['readings']['A']['current']=None
            elif corrupt=='stale_zero':bad[0]['audio_seconds']=1
            elif corrupt=='wrong_clock':
                for row in bad[2:]:
                    value=row['readings']['A'].get('current')
                    if value is not None:row['readings']['A']['current']=value+4
            else:bad[0]['readings']['B']['state']='active'
            with self.subTest(corrupt=corrupt),self.assertRaises(ValueError):player_window(bad,'A','B')
        if not (source/'whole.wav').exists():return
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary)
            for name in ('whole.wav','timeline.jsonl','session.json','capture_status.json'):
                shutil.copy2(source/name,folder/name)
            result=segment(folder)
            self.assertEqual(set(result['bounds_seconds']),{'A','B'})

    def test_four_stale_zero_frames_recover_to_original_clock_without_restarting(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);rows=capture(folder,('Input','A','B'),(8,5,4))
            active=[row for row in rows if row['label']=='Input']
            for index,row in enumerate(active):
                if index%2:row['readings']['Input']['current']=None
            for index in (14,16,18,20):active[index]['readings']['Input']['current']=0
            (folder/'timeline.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
            self.assertEqual(segment(folder)['segmentation_version'],VERSION)

    def test_observed_zero_starts_a_round_even_when_old_journal_omits_preclick_idle(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);rows=capture(folder,('Input','A','B'),(8,5,4))
            rows=[row for row in rows if row['audio_seconds']>=1]
            (folder/'timeline.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
            self.assertEqual(segment(folder)['segmentation_version'],VERSION)

    def test_startup_partial_audio_before_verified_round_is_not_used_as_input(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);capture(folder,('Input','A','B'),(8,5,4))
            with wave.open(str(folder/'whole.wav'),'rb') as audio:
                rate=audio.getframerate();data=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').copy()
            data[round(.2*rate):round(.5*rate)]=10000
            with wave.open(str(folder/'whole.wav'),'wb') as audio:
                audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(rate);audio.writeframes(data.tobytes())
            self.assertAlmostEqual(segment(folder)['bounds_seconds']['Input'][0],.95)

    def test_integer_start_interval_does_not_create_a_spurious_audio_delay(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);rows=capture(folder,('Input','A','B'),(3,11,11))
            rows=[row for row in rows if row['audio_seconds']>=2]
            for row in rows:row['audio_seconds']-=.04
            (folder/'timeline.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
            result=segment(folder)
            self.assertTrue(all(value['measured_audiovisual_offset_seconds']==0 for value in result['estimates'].values()))

    def test_autoplay_idle_zero_after_near_end_is_not_a_new_question_or_restart(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);rows=capture(folder,('Input','A','B'),(8,5,4))
            for row in rows:
                if row['audio_seconds']>=14.12:row['readings']['A']['current']=0
            (folder/'timeline.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
            result=segment(folder)
            self.assertEqual(result['estimates']['A']['end_evidence'],'idle_reset_and_successor_active')

    def test_live_recording_tracks_each_player_without_needing_integer_digits(self):
        from integrated_app import RecordedWorkflow
        from playback import Reading
        from vision import Target
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            flow=object.__new__(RecordedWorkflow)
            flow.audio_folder=Path(temporary);flow.audio_zero=10.;flow.last_capture_at=11.
            flow.round_captured=False;flow.settings=SimpleNamespace(player_order=('Input','A','B'))
            flow.detector=SimpleNamespace(timer_failures={})
            flow.targets={name:Target(name,(0,0,2,2),(0,4,2,2),'idle',1) for name in flow.settings.player_order}
            flow.send=Mock();flow.log=Mock();flow.check_capture_signal=Mock()
            for active in flow.settings.player_order:
                readings={name:Reading('active' if name==active else 'idle',None,None)
                          for name in flow.settings.player_order}
                flow.preview(np.zeros((12,20,3),np.uint8),readings,'observing')
                current=json.loads((flow.audio_folder/'first_round_live.json').read_text(encoding='utf-8'))
                self.assertEqual(current['current_player'],active)
                self.assertEqual(current['audio_seconds'],1.)

    def test_isolated_wrong_digits_do_not_erase_observed_first_round(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);rows=capture(folder,('Input','A','B'),(8,5,4))
            active=[row for row in rows if row['label']=='Input']
            active[15]['readings']['Input']['current']=0
            active[16]['readings']['Input']['current']=0
            active[23]['readings']['Input']['current']=6
            (folder/'timeline.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
            result=segment(folder)
            self.assertGreaterEqual(len(result['estimates']['Input']['timer_anomalies']),2)

    def test_long_timer_zero_ocr_outage_recovers_on_original_timeline(self):
        for outage in (3,5,8):
            with self.subTest(outage=outage),tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
                folder=Path(temporary);rows=capture(folder,('Input','A','B'),(20,5,4))
                active=[row for row in rows if row['label']=='Input']
                for row in active[24:24+outage*4]:row['readings']['Input']['current']=0
                (folder/'timeline.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
                result=segment(folder)
                self.assertGreater(len(result['estimates']['Input']['timer_anomalies']),outage*3)

    def test_live_five_false_zero_frames_are_not_a_restart(self):
        source=ROOT/'audio_lab/sessions/integrated_session_20261014_152927_733190'
        captured=source/'recovery_attempts/failed_1'
        if not (captured/'whole.wav').exists():self.skipTest('local live recording unavailable')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary)
            for filename in ('whole.wav','timeline.jsonl'):shutil.copy2(captured/filename,folder/filename)
            shutil.copy2(source/'session.json',folder/'session.json')
            result=segment(folder)
            self.assertGreaterEqual(len(result['estimates']['B']['timer_anomalies']),5)

    def test_first_round_automatically_handles_unrelated_lengths_lag_and_missing_digits(self):
        for durations in ((1,2,3),(4,2,1),(8,5,4),(20,12,15)):
            for lag in (-.4,0,.9,1.4):
                for missing in (False,True):
                    with self.subTest(durations=durations,lag=lag,missing=missing), \
                         tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
                        folder=Path(temporary);capture(folder,('Input','A','B'),durations,lag,missing)
                        result=segment(folder)
                        self.assertEqual(result['segmentation_version'],VERSION)
                        for name,duration in zip(('Input','A','B'),durations):
                            a,b=result['bounds_seconds'][name]
                            self.assertAlmostEqual(b-a,duration,delta=.5)
                            self.assertIn(result['estimates'][name]['end_evidence'],
                                ('idle_and_successor_active','two_idle_completed_samples'))

    def test_ab_only_is_dynamic_too(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);capture(folder,('A','B'),(3,6),.9,True)
            self.assertEqual(segment(folder)['player_order'],['A','B'])
            self.assertFalse((folder/'Input.wav').exists())

    def test_pause_restart_overlap_missing_start_and_missing_end_are_rejected(self):
        for mode in ('pause','restart','overlap','missing_start','missing_end'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
                folder=Path(temporary);rows=capture(folder,('Input','A','B'),(8,5,4))
                active=[row for row in rows if row['label']=='Input']
                if mode=='pause':
                    for row in active[9:11]:row['readings']['Input']['state']='idle'
                elif mode=='restart':
                    for index,row in enumerate(active[12:]):row['readings']['Input']['current']=index//4
                elif mode=='overlap':active[8]['readings']['A']['state']='active'
                elif mode=='missing_start':active[0]['readings']['Input']['current']=5
                else:
                    rows=[row for row in rows if not (row['readings']['B']['state']=='idle'
                          and row['readings']['B']['current']==4)]
                (folder/'timeline.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
                with self.assertRaises(ValueError):segment(folder)
                self.assertFalse((folder/'clip_manifest.json').exists())

    def test_real_different_questions_use_one_identical_first_round_method(self):
        names=('20261014_130511_051552','20261014_131802_067002','20261014_132442_297441',
               '20261014_133001_092795','20261014_133539_059395','20261014_134331_754114')
        for name in names:
            source=ROOT/'audio_lab'/'sessions'/('integrated_session_'+name)
            captured=source if (source/'timeline.jsonl').exists() else source/'recovery_attempts'/'failed_1'
            if not (captured/'whole.wav').exists():continue
            with self.subTest(question=name),tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
                folder=Path(temporary)
                for filename in ('whole.wav','timeline.jsonl'):shutil.copy2(captured/filename,folder/filename)
                metadata=json.loads((source/'session.json').read_text(encoding='utf-8'))
                metadata['segmentation_version']=VERSION
                (folder/'session.json').write_text(json.dumps(metadata),encoding='utf-8')
                self.assertEqual(segment(folder)['segmentation_version'],VERSION)


if __name__=='__main__':unittest.main()
