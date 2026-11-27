import builtins,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

class HeadlessReferenceGateTests(unittest.TestCase):
    def test_reference_evidence_validation_does_not_import_ui_or_opencv(self):
        from audio_lab.reference_conversation_evidence import bound_choice
        original=builtins.__import__
        def restricted(name,*args,**kwargs):
            if name in ('cv2','conversation_reference'):
                raise AssertionError('Headless evidence must not import '+name)
            return original(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'identity.json').write_text(json.dumps([['prompt','12345678'],['run','12345']]))
            with patch('builtins.__import__',side_effect=restricted):
                self.assertEqual(bound_choice(folder,refresh=False),('Unknown',None))
