import json,tempfile,unittest
from pathlib import Path
from audio_lab.audio_notes_checkpoint import load,signature


class AudioNotesCheckpointTests(unittest.TestCase):
    def test_resume_requires_same_identity_audio_prompt_and_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            old=Path(tmp)/'old';new=Path(tmp)/'new'
            for folder in (old,new):
                folder.mkdir()
                (folder/'identity.json').write_text(json.dumps([['prompt','12345678'],['run','12345']]))
                for name in 'AB':(folder/(name+'.wav')).write_bytes(name.encode())
            key=signature(old,'cpu','describe')
            notes={'A':[{'start':0,'end':8,'text':'Measured delivery.'}],'B':[]}
            (old/'audio_notes_checkpoint.json').write_text(json.dumps({'signature':key,'notes':notes}))
            self.assertEqual(load(new,signature(new,'cpu','describe')),notes)
            self.assertEqual(load(new,signature(new,'cuda','describe')),{'A':[],'B':[]})
            self.assertEqual(load(new,signature(new,'cpu','other')),{'A':[],'B':[]})
            (new/'A.wav').write_bytes(b'changed')
            self.assertEqual(load(new,signature(new,'cpu','describe')),{'A':[],'B':[]})
