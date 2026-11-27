import unittest
import numpy as np
from conversation_listening import Replay,initial_replays,suspicious_replays,timeline_box,audio_focus_windows
from conversation_replay import ReplayDriver
from tests.conversation_replay_fake import VirtualPlayers


class ListeningTests(unittest.TestCase):
    def test_optional_check_starts_with_requested_side_and_includes_counterpart(self):
        from conversation_listening import requested_short_replays
        actions=requested_short_replays({'players':['B']},{'A':81,'B':89})
        self.assertEqual([(a.player,a.start,a.end) for a in actions],[('B',0,4),('A',0,4)])

    def test_optional_specific_segments_are_short_and_require_player_timebase(self):
        from conversation_listening import requested_short_replays
        request={'players':['A'],'timebase':'player_seconds','segments':{'A':[20,30],'B':[22,32]}}
        actions=requested_short_replays(request,{'A':81,'B':89})
        self.assertEqual([(a.start,a.end) for a in actions],[(20,24),(22,26)])
        request['timebase']='unverified_recording_seconds'
        with self.assertRaises(ValueError):requested_short_replays(request,{'A':81,'B':89})

    def test_background_short_uses_play_on_ended_player_without_waveform_seek(self):
        class EndedPlayers(VirtualPlayers):
            def picture(self,name):
                image,player=super().picture(name)
                if player['timer'][0]==player['timer'][1]:player['control']='play '+name.lower()
                return image,player
            def click_player(self,image,player,before_press):
                before_press()
                name=player['name'];p=self.players[name]
                if p['playing']:p['playing']=False
                else:p.update(position=0.,playing=True)
                self.clicks.append({'player':name,'action':'play' if p['playing'] else 'pause'})
        flow=EndedPlayers();flow.seek_works=False
        driver=ReplayDriver(flow,[Replay('b','B','background_short',0,4,'parallel_real_listening')],lambda:flow.now)
        self.drain(flow,driver)
        self.assertEqual([r['action'] for r in flow.clicks],['play','pause'])
        self.assertEqual(driver.completed[0]['verified_end'],4)

    def test_seek_pointer_uses_the_interactive_body_instead_of_border(self):
        from conversation_listening import seek_target
        bar=(50,100,1000,20)
        x,y,w,h=seek_target(bar,0,100)
        self.assertEqual((x,y,w,h),(51,109,3,2))
    def test_identical_pending_intervals_merge_but_completed_ones_can_be_rechecked(self):
        flow=VirtualPlayers();actions=initial_replays(flow.durations)
        driver=ReplayDriver(flow,actions,lambda:flow.now)
        original=next(a for a in actions if a.id=='A_long')
        duplicate=Replay('new_reason','A',original.kind,original.start,original.end,'new_evidence')
        driver.extend([duplicate])
        self.assertEqual(len(driver.queue),len(actions))
        self.assertEqual(driver.merged[0]['covered_by'],'A_long')
        driver.queue=[];driver.completed=[original.to_dict()]
        later=Replay('later_reason','A',original.kind,original.start,original.end,'later_evidence')
        driver.extend([later])
        self.assertEqual(driver.queue,[later])
    def drain(self,flow,driver):
        for _ in range(1000):
            if not driver.pending:return
            driver.tick();flow.advance(.5)
        self.fail('Replay queue did not finish')

    def test_short_long_separate_sides_verified_and_paused(self):
        flow=VirtualPlayers();driver=ReplayDriver(flow,initial_replays(flow.durations),lambda:flow.now)
        self.drain(flow,driver)
        self.assertEqual([x['id'] for x in driver.completed],['A_short','B_short','A_long','B_long'])
        self.assertTrue(all(not p['playing'] for p in flow.players.values()))
        self.assertTrue(all(len(m['path'])>=12 for m in flow.motions))

    def test_early_model_result_does_not_discard_pending_replays(self):
        import time
        from unittest.mock import Mock
        from conversation_auto import ConversationAuto
        flow=VirtualPlayers();driver=ReplayDriver(flow,initial_replays(flow.durations),lambda:flow.now)
        driver.tick() # The model can complete while the first seek is pending.
        self.assertTrue(driver.pending)
        parent=ConversationAuto.__new__(ConversationAuto)
        parent.replay_driver=driver;parent.replay_interrupted=False
        parent.load_source_replay_plan=Mock();parent.load_judgment_replay_plan=Mock();parent.status=Mock();parent.event=Mock()
        parent.event.is_set.return_value=False
        parent.analysis_tick=lambda:(driver.tick(),flow.advance(.5))
        parent.finish_replays(time.monotonic()+5)
        self.assertEqual(len(driver.completed),4)

    def test_seek_autoplays_and_tiny_clips_do_not_duplicate_full_replays(self):
        flow=VirtualPlayers({'A':3,'B':5});flow.seek_autoplays=True
        driver=ReplayDriver(flow,initial_replays(flow.durations),lambda:flow.now)
        self.drain(flow,driver)
        self.assertEqual([x['id'] for x in driver.completed],['A_long','B_long'])

    def test_failed_seek_is_not_counted_or_retried_blindly(self):
        flow=VirtualPlayers();flow.seek_works=False
        driver=ReplayDriver(flow,[Replay('a','A','short',0,5,'test')],lambda:flow.now)
        with self.assertRaisesRegex(RuntimeError,'起点'):self.drain(flow,driver)
        self.assertEqual(driver.completed,[])
        self.assertEqual(len([x for x in flow.clicks if x['action']=='seek']),1)

    def test_identity_and_takeover_block_clicks(self):
        flow=VirtualPlayers();flow.identity_valid=False
        driver=ReplayDriver(flow,initial_replays(flow.durations),lambda:flow.now)
        with self.assertRaises(RuntimeError):driver.tick()
        self.assertEqual(flow.clicks,[])
        flow=VirtualPlayers();flow.manual=True
        driver=ReplayDriver(flow,initial_replays(flow.durations),lambda:flow.now)
        with self.assertRaises(RuntimeError):driver.tick()
        self.assertEqual(flow.clicks,[])

    def test_cancel_never_starts_another_replay(self):
        flow=VirtualPlayers();flow.event.set()
        driver=ReplayDriver(flow,initial_replays(flow.durations),lambda:flow.now)
        with self.assertRaises(RuntimeError):driver.tick()
        self.assertEqual(flow.clicks,[])

    def test_cues_require_adjacent_active_windows_and_verified_mapping(self):
        evidence={'models':{'pella':{'inputs':{'A':{'windows':[
            {'start':10,'end':14,'fake_score':.99,'energy_active_fraction':.8},
            {'start':12,'end':16,'fake_score':.99,'energy_active_fraction':.8}]},
            'B':{'windows':[{'start':0,'end':4,'fake_score':.99,'energy_active_fraction':.2}]}}}}}
        durations={'A':27,'B':27}
        actions=suspicious_replays(evidence,durations)
        self.assertEqual([(a.player,a.kind,a.start) for a in actions],[('A','long',0)])
        actions=suspicious_replays(evidence,durations,{'A':{'verified':True,'audio_seconds_at_player_zero':1}})
        self.assertEqual((actions[0].start,actions[0].end),(8,16))
        flow=VirtualPlayers();driver=ReplayDriver(flow,[],lambda:flow.now)
        driver.extend(actions);driver.extend(actions)
        self.assertEqual(len(driver.queue),1)
        self.assertEqual(audio_focus_windows(evidence,durations)['A'],[9,17])

    def test_waveform_geometry_fails_closed_when_missing(self):
        flow=VirtualPlayers();image,player=flow.find('A')
        self.assertIsNotNone(timeline_box(image,player))
        self.assertIsNone(timeline_box(np.full_like(image,255),player))

    def test_replay_failure_preserves_background_analysis_and_blocks_fill(self):
        from conversation_auto import ConversationAuto
        from unittest.mock import Mock
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.load_source_replay_plan=Mock();flow.load_judgment_replay_plan=Mock();flow.replay_interrupted=False;flow.replay_error=None
        flow.mouse=Mock();flow.mouse.check_observation.return_value=False
        flow.replay_driver=Mock();flow.replay_driver.pending=True
        flow.replay_driver.tick.side_effect=RuntimeError('seek failed')
        flow.status=Mock()
        flow.analysis_tick() # UI error is contained; model polling may continue.
        self.assertTrue(flow.replay_interrupted)
        self.assertEqual(flow.replay_error,'seek failed')
        with self.assertRaisesRegex(RuntimeError,'seek failed'):flow.finish_replays(1000)

    def test_model_wait_motion_is_bounded_and_never_clicks(self):
        from conversation_auto import ConversationAuto
        from unittest.mock import Mock,patch
        import random,threading
        backend=VirtualPlayers();image,player=backend.find('B')
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.next_model_motion=0;flow.last_player=player;flow.event=threading.Event()
        flow.background_listening=True;flow.hwnd=1
        flow.waiting_motion_enabled=True
        flow.grab=Mock(return_value=(image,None))
        flow.mouse=Mock();flow.mouse.rng=random.Random(42)
        flow.mouse.check_observation.return_value=False
        flow.read_player=Mock(return_value=(image,player))
        with patch('conversation_auto.time.monotonic',return_value=100):
            flow.model_wait_motion();flow.model_wait_motion()
        flow.mouse.observation_glide.assert_called_once();flow.mouse.click_box.assert_not_called()
        flow.mouse.move.assert_not_called();flow.read_player.assert_not_called()
        self.assertEqual(flow.next_activity_glide,104)
