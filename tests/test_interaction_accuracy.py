"""Interior click targets and bounded, state-verified missed-click recovery."""
import random,unittest
from unittest.mock import Mock,patch
import numpy as np
from conversation_auto import ConversationAuto
from conversation_pointer import nearby_clear_point,page_scroll_point
from conversation_replay import ReplayDriver
from conversation_listening import Replay
from tests.conversation_replay_fake import VirtualPlayers

class InteractionAccuracyTests(unittest.TestCase):
    def test_missed_resume_is_retried_once_only_while_still_paused_at_start(self):
        backend=VirtualPlayers();original=backend.mouse.click_box;missed=[]
        def click(box,shape,before_press=None,**kwargs):
            if 140<=box[1]<=175 and not backend.players[backend.visible]['playing'] and not missed:
                if before_press:before_press()
                missed.append(True);backend.clicks.append({'player':backend.visible,'action':'missed_play'});return
            return original(box,shape,before_press=before_press,**kwargs)
        backend.mouse.click_box=click
        driver=ReplayDriver(backend,[Replay('resume','A','background_short',2,7,'test')],lambda:backend.now)
        for _ in range(160):
            if not driver.pending:break
            driver.tick();backend.advance(.5)
        self.assertFalse(driver.pending)
        self.assertEqual(len(driver.completed),1)
        starts=[row['action'] for row in backend.clicks if row['action'] in ('missed_play','play')]
        self.assertEqual(starts,['missed_play','play'])
    def test_scroll_uses_nearby_verified_outer_gutter_instead_of_crossing_right(self):
        image=np.full((900,2200,3),255,np.uint8)
        players={'A':{'header':(550,300,150,20)}}
        point=page_scroll_point(image,players,rng=random.Random(4),position=(600,450))
        self.assertEqual(point[0],490)
        self.assertTrue(900*.43<=point[1]<=900*.61)

    def test_second_reference_alone_cannot_authorize_left_gutter(self):
        image=np.full((900,2200,3),255,np.uint8)
        point=page_scroll_point(image,{'Reference2':{'header':(1120,300,150,20)}},position=(1000,450))
        self.assertEqual(point[0],int(2200*.97))

    def test_scroll_does_not_choose_obstructed_left_gutter(self):
        image=np.full((900,2200,3),255,np.uint8);image[:,470:510]=20
        point=page_scroll_point(image,{'A':{'header':(550,300,150,20)}},position=(600,450))
        self.assertEqual(point[0],int(2200*.97))
    def test_play_pause_click_uses_button_interior_instead_of_one_pixel_edge(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.mouse=Mock();flow.park_player_pointer=Mock()
        player={'name':'A','button':(100,190,60,20),'header':(90,100,160,20)}
        with patch('conversation_ocr.button_bounds',return_value=(90,180,100,40)):
            flow.click_player(np.full((400,500,3),255,np.uint8),player)
        x,y,w,h=flow.mouse.click_box.call_args.args[0]
        self.assertGreaterEqual(h,3)
        self.assertTrue(90<x<x+w<190 and 180<y<y+h<220)

    def test_nearby_clearance_varies_inside_safe_space(self):
        image=np.full((600,1000,3),255,np.uint8)
        player={'name':'A','header':(100,100,700,25),'button':(100,220,80,30)}
        points={nearby_clear_point(image,player,random.Random(seed)) for seed in range(40)}
        self.assertGreater(len(points),5)
        self.assertTrue(any(x<140 for x,y in points) and any(x>140 for x,y in points))
        self.assertTrue(all(3<x<970 and 3<y<565 for x,y in points))

    def test_waiting_does_not_send_gratuitous_right_gutter_motion(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.background_listening=True;flow.mouse=Mock()
        flow.activity_glide(np.full((600,1000,3),255,np.uint8))
        flow.mouse.observation_glide.assert_not_called();flow.mouse.move.assert_not_called()

    def test_one_missed_pause_is_retried_after_fresh_running_states(self):
        backend=VirtualPlayers();backend.players['A'].update(position=1.,playing=True)
        original=backend.mouse.click_box;missed=[]
        def click(box,shape,before_press=None,**kwargs):
            if not missed:
                if before_press:before_press()
                missed.append(True);backend.clicks.append({'player':'A','action':'missed_pause'});return
            return original(box,shape,before_press=before_press,**kwargs)
        backend.mouse.click_box=click;driver=ReplayDriver(backend,[],lambda:backend.now)
        _,player=backend.find('A');result=driver.pause(player)
        self.assertNotEqual(result['control'],'pause')
        self.assertEqual([row['action'] for row in backend.clicks],['missed_pause','pause'])

    def test_manual_takeover_after_a_miss_never_receives_a_retry(self):
        backend=VirtualPlayers();backend.players['A'].update(position=1.,playing=True)
        def click(box,shape,before_press=None,**kwargs):
            if before_press:before_press()
            backend.manual=True
        backend.mouse.click_box=Mock(side_effect=click);driver=ReplayDriver(backend,[],lambda:backend.now)
        _,player=backend.find('A')
        with self.assertRaisesRegex(RuntimeError,'人工接管'):driver.pause(player)
        self.assertEqual(backend.mouse.click_box.call_count,1)

    def test_persistent_pause_miss_stops_after_one_verified_retry(self):
        backend=VirtualPlayers();backend.players['A'].update(position=1.,playing=True)
        def miss(box,shape,before_press=None,**kwargs):
            if before_press:before_press()
        backend.mouse.click_box=Mock(side_effect=miss)
        driver=ReplayDriver(backend,[],lambda:backend.now);_,player=backend.find('A')
        with self.assertRaisesRegex(RuntimeError,'一次核验补点'):driver.pause(player)
        self.assertEqual(backend.mouse.click_box.call_count,2)

    def test_delayed_success_is_not_clicked_again_into_play(self):
        backend=VirtualPlayers();backend.players['A'].update(position=1.,playing=True)
        backend.mouse.click_box=Mock(side_effect=lambda box,shape,before_press=None,**kwargs:before_press())
        original_wait=backend.mouse.wait;waits=[]
        def wait(seconds):
            original_wait(seconds);waits.append(seconds)
            if len(waits)==3:backend.players['A']['playing']=False
        backend.mouse.wait=wait
        driver=ReplayDriver(backend,[],lambda:backend.now);_,player=backend.find('A')
        self.assertNotEqual(driver.pause(player)['control'],'pause')
        self.assertEqual(backend.mouse.click_box.call_count,1)
