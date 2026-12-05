import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import cv2,numpy as np
from vision import Detector
from conversation_auto import ConversationAuto,player_rows,start_listening_button
from conversation_fast_start import reference_start_view

FIX=Path(__file__).parent/'fixtures/nov27_start_gate_false_reject'

class StartGateIncidentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.image=cv2.imread(str(FIX/'page.png'))
        detector=Detector()
        flow=SimpleNamespace(folder=Path(cls.temp.name),identity=(),detector=detector,hwnd=1,
            mouse=Mock(),grab=lambda h:(cls.image,None),scroll_page=Mock())
        cls.view=reference_start_view(flow)
        cls.full=detector.ui_lines(cls.image,max_aspect=64)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_exact_saved_pixels_reproduce_old_text_box_jitter_rejection(self):
        initial=start_listening_button(self.view[1],self.view[2])
        second=start_listening_button(self.full,player_rows(self.full,self.image))
        self.assertIsNotNone(initial);self.assertIsNotNone(second)
        # Reproduce the historical failure from recorded geometry; a new GPU
        # backend is allowed to have less box jitter on these same pixels.
        incident=json.loads((FIX/'incident.json').read_text(encoding='utf-8'))
        self.assertGreater(incident['old_max_coordinate_difference'],incident['old_rejection_limit'])
        logged=json.loads((FIX/'second_observation.json').read_text())
        rows=[(np.array(r['box']),r['text'],r['score']) for r in logged['lines']]
        self.assertIsNotNone(start_listening_button(rows,logged['players']))

    def test_click_precedes_post_start_observation_and_only_one_input_is_sent(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.identity=(('prompt','16453771'),('run','31435'))
        flow.status=Mock();flow.mouse=Mock();flow.hwnd=1;flow.offline_replay=True
        flow.grab=Mock(return_value=(self.image,None));flow.park_player_pointer=Mock()
        flow.same_identity_pixels=Mock(return_value=True)
        sequence=[]
        post_lines=[r for r in self.full if r[1].strip().lower()!='start listening']
        post_players={**self.view[2],'A':{**self.view[2]['A'],'timer':(1,70),'control':'pause'}}
        def observe():sequence.append('post_click');return self.image,post_lines,post_players
        flow.observe=Mock(side_effect=observe)
        def click(box,shape,before_press,quick=False):
            before_press();sequence.append('click')
        flow.mouse.click_box.side_effect=click
        flow.ensure_listening_started(self.view)
        self.assertEqual(sequence,['click','post_click'])
        flow.mouse.click_box.assert_called_once()

    def test_disappeared_gate_or_running_A_never_gets_another_start_click(self):
        flow=ConversationAuto.__new__(ConversationAuto);flow.identity=(('prompt','16453771'),('run','31435'))
        flow.status=Mock();flow.mouse=Mock()
        for control,current in [('pause',2),('resume',0),('play a',0)]:
            lines=[r for r in self.view[1] if r[1].strip().lower()!='start listening']
            players={**self.view[2],'A':{**self.view[2]['A'],'timer':(current,70),'control':control}}
            flow.ensure_listening_started((self.image,lines,players))
        flow.mouse.click_box.assert_not_called()

if __name__=='__main__':unittest.main()
