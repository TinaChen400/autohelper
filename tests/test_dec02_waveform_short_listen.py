"""Real failed B pixels and production replay dispatch, with virtual input."""
import json,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import cv2
from conversation_listening import timeline_box,Replay
from conversation_replay import ReplayDriver

FIX=Path('tests/fixtures/dec02_waveform_short_listen')

class WaveformShortListenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image=cv2.imread(str(FIX/'analysis_listening_interruption.png'))
        cls.players=json.loads((FIX/'recognized_players.json').read_text(encoding='utf-8'))['players']

    def test_actual_hovered_B_waveform_is_located_without_cursor_protrusion(self):
        bar=timeline_box(self.image,self.players['B'])
        self.assertIsNotNone(bar)
        x,y,w,h=bar
        self.assertTrue(730<=x<=742 and 723<=y<=730 and 980<=w<=995 and 20<=h<=30)
        self.assertIsNotNone(timeline_box(self.image,self.players['A']))

    def test_actual_B_pixels_dispatch_one_verified_seek_instead_of_retry_loop(self):
        f=SimpleNamespace(verify_replay_identity=Mock(),status=Mock(),event=threading.Event(),
            find=lambda name:(self.image,self.players[name]),
            read_player=lambda anchor:(self.image,self.players[anchor['name']]),mouse=Mock())
        f.mouse.click_box.side_effect=lambda box,shape,before_press:before_press()
        driver=ReplayDriver(f,[])
        driver.begin(Replay('B_incident','B','background_short',3.,7.,'incident_replay'))
        self.assertEqual(driver.active['phase'],'seeking')
        f.mouse.click_box.assert_called_once()

    def test_first_round_can_play_without_waveform_seek(self):
        p={**self.players['B'],'timer':(38,38),'control':'play b'}
        f=SimpleNamespace(verify_replay_identity=Mock(),status=Mock(),event=threading.Event(),
            find=lambda name:(self.image,p),read_player=lambda anchor:(self.image,p),mouse=Mock())
        f.mouse.click_box.side_effect=lambda box,shape,before_press:before_press()
        driver=ReplayDriver(f,[])
        driver.begin(Replay('B_first','B','background_short',0.,4.,'first_round'))
        self.assertEqual(driver.active['phase'],'restarting')
        self.assertEqual(f.mouse.click_box.call_args.args[0],p['button'])

    def test_plain_background_cannot_be_treated_as_a_waveform(self):
        self.assertIsNone(timeline_box(self.image*0+255,self.players['B']))
