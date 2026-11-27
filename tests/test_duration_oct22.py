import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
import hashlib
from unittest.mock import Mock
import numpy as np
from playback import current_field_consensus,duration_field_consensus
from audio_lab.observed_segments import player_window
from audio_lab.capture_end_evidence import load_end_confirmation


class DurationRepairTests(unittest.TestCase):
    def test_literal_fields_across_seconds_and_minute_boundaries(self):
        image=np.full((100,500,3),255,np.uint8)
        for seconds in (0,2,3,4,8,9,10,12,19,20,29,30,39,45,59,60,61,99,106,119,120,3599):
            with self.subTest(seconds=seconds):
                text=f'{seconds//60}:{seconds%60:02}'
                detector=SimpleNamespace(ocr=Mock(return_value=([[text,.99]],None)))
                self.assertEqual(current_field_consensus(detector,image,(10,20,32,32)),seconds)
                if seconds:self.assertEqual(duration_field_consensus(detector,image,(10,20,32,32)),seconds)

    def test_conflicting_digits_and_missing_colon_are_not_repaired(self):
        image=np.full((100,500,3),255,np.uint8)
        detector=SimpleNamespace(ocr=Mock(side_effect=[([[v,.99]],None) for v in ['0:19','0:10']*3]))
        self.assertIsNone(current_field_consensus(detector,image,(10,20,32,32)))
        detector=SimpleNamespace(ocr=Mock(return_value=([['019',.99]],None)))
        self.assertIsNone(current_field_consensus(detector,image,(10,20,32,32)))

    def test_sparse_two_second_clip_requires_independent_saved_end(self):
        def row(t,state,current):
            return {'audio_seconds':t,'readings':{'B':{'state':state,'current':current,'total':2}}}
        rows=[row(0,'idle',0),row(1,'active',1),row(2,'idle',2),row(2.5,'idle',2)]
        confirmation={'audio_seconds':2.5,'readings':{'B':{'state':'idle','current':2,'total':2}}}
        self.assertEqual(player_window(rows,'B',end_confirmation=confirmation)['active_samples'],1)
        with self.assertRaises(ValueError):player_window(rows,'B')
        bad=copy.deepcopy(confirmation);bad['readings']['B']['current']=1
        with self.assertRaises(ValueError):player_window(rows,'B',end_confirmation=bad)

    def test_one_sample_cannot_authorize_longer_audio(self):
        rows=[{'audio_seconds':t,'readings':{'B':{'state':s,'current':v,'total':19}}}
              for t,s,v in [(0,'idle',0),(1,'active',1),(19,'idle',19),(19.5,'idle',19)]]
        with self.assertRaises(ValueError):
            player_window(rows,'B',end_confirmation={'audio_seconds':19.5,'readings':{'B':{'state':'idle','current':19,'total':19}}})

    def test_false_completed_total_cannot_override_capture_duration(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            files=('whole.wav','timeline.jsonl','capture_end_frame.png')
            for name in files:(folder/name).write_bytes(b'unchanged fixture')
            value={'question_marker':[['prompt','670638'],['run','25481']],
                'audio_seconds':25,'readings':{'Input':{'state':'idle','current':10,'total':10}},
                'sha256':{name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in files}}
            (folder/'end_frame_confirmation.json').write_text(json.dumps(value),encoding='utf-8')
            rows=[{'audio_seconds':25,'readings':{'Input':{'total':19}}}]
            metadata={'question_marker':value['question_marker'],'player_order':['Input']}
            self.assertIsNone(load_end_confirmation(folder,rows,metadata,26))
            value['readings']['Input'].update(current=19,total=19)
            (folder/'end_frame_confirmation.json').write_text(json.dumps(value),encoding='utf-8')
            self.assertIsNotNone(load_end_confirmation(folder,rows,metadata,26))
