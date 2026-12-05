import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from v2_audio_policy import omit_auxiliary,POLICY

class AudioPolicyTests(unittest.TestCase):
    def test_auxiliary_omission_has_no_fake_observations_and_exact_audio_hashes(self):
        import hashlib
        with tempfile.TemporaryDirectory() as root,patch.dict(os.environ,{'AUTOHELPER_WORKFLOW_V2':'1'}):
            folder=Path(root)
            for name in 'AB':(folder/(name+'.wav')).write_bytes(name.encode())
            profile={'scope':'spoken_delivery','required_answers':['overall']}
            self.assertTrue(omit_auxiliary(folder,profile,'cuda'))
            row=json.loads((folder/'phrase_interruption_check.json').read_text())
            self.assertEqual(row['state'],'not_run');self.assertEqual(row['candidates'],{})
            self.assertEqual(row['policy'],POLICY)
            self.assertEqual(row['audio_sha256']['A'],hashlib.sha256(b'A').hexdigest())
            self.assertFalse(omit_auxiliary(folder,{**profile,'required_answers':['naturalness','overall']},'cuda'))
            with self.assertRaises(RuntimeError):omit_auxiliary(folder,profile,'cpu')
        with patch.dict(os.environ,{'AUTOHELPER_WORKFLOW_V2':'0'}):
            self.assertFalse(omit_auxiliary('missing',profile,'cuda'))

    def test_start_gate_retained_ink_height_variation_is_not_position_change(self):
        import numpy as np
        from types import SimpleNamespace
        from v2_gate_guard import validate
        identity=(('prompt','16453547'),('run','35387'))
        expected={'header':(740,700,100,20),'button':(742,755,54,27),'timer':(0,85),'control':'play a'}
        actual={**expected,'button':(746,760,50,19)}
        flow=SimpleNamespace(identity=identity,mouse=SimpleNamespace(interference_count=0),log=lambda *a,**k:None,
            detector=SimpleNamespace(read_question_marker=lambda *a,**k:identity,ui_lines=lambda *a,**k:[(np.zeros((4,2)),'Start listening',.99)]))
        with patch('conversation_auto.player_rows',return_value={'A':actual}):
            self.assertTrue(validate(flow,np.ones((1000,1400,3),dtype=np.uint8),(730,740,100,20),expected))
        with patch('conversation_auto.player_rows',return_value={'A':{**actual,'button':(800,760,50,19)}}):
            self.assertFalse(validate(flow,np.ones((1000,1400,3),dtype=np.uint8),(730,740,100,20),expected))
