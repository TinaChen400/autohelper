import json,tempfile,unittest
from pathlib import Path
from v2_legacy_capture import playback_identity
from unittest.mock import patch
import hashlib

class LegacyIdentityTests(unittest.TestCase):
    def test_legacy_partial_dynamic_overall_cannot_bypass_rationale_validation(self):
        from v2_form_binding import read
        from types import SimpleNamespace
        screen={'rows':[{'key':'overall','options':{'Response A':(), 'Response B':(), 'Both Good':(), 'Both Bad':()},'label_box':(1,2,3,4)}],'submit_boxes':[()], 'dynamic_schema_complete':True}
        with patch('v2_form_binding.checked_screen',return_value=screen):
            with self.assertRaises(RuntimeError):read(SimpleNamespace(rating_lines=lambda im:[]),None,recognized_type=True)
            lines=[(None,'Rationale for Overall Preference (minimum 50 characters)',.99),(None,'Cannot evaluate this pair?',.99)]
            result=read(SimpleNamespace(rating_lines=lambda im:lines),None,recognized_type=True)
            self.assertTrue(result['overall_only']);self.assertTrue(result['rationale_required'])
    def test_copied_original_chain_checks_hash_before_raw_validation(self):
        from v2_legacy_capture import restore_chain
        identity={'prompt':'16453547','run':'35387'}
        with tempfile.TemporaryDirectory() as root:
            original=Path(root)/'original';copied=Path(root)/'copied';dest=Path(root)/'dest'
            for folder in (original,copied,dest):folder.mkdir()
            for folder in (original,copied):
                (folder/'identity.json').write_text(json.dumps(identity))
                (folder/'A_playback.json').write_text('{}')
                (folder/'A.wav').write_bytes(b'original-audio')
            (copied/'A_restored.json').write_text(json.dumps({'source':str(original),'identity':identity,'audio_sha256':hashlib.sha256(b'original-audio').hexdigest()}))
            with patch('conversation_resume.restore_recording',return_value=True) as validate:
                self.assertTrue(restore_chain(copied,dest,identity,'A',85))
                validate.assert_called_once_with(original,dest,identity,'A',85)
            (copied/'A.wav').write_bytes(b'changed-audio')
            with patch('conversation_resume.restore_recording') as validate:
                self.assertFalse(restore_chain(copied,dest,identity,'A',85))
                validate.assert_not_called()
    def test_cursor_damaged_both_requires_literal_good_or_bad(self):
        from v2_form_reader import local_tie_option
        for text in ('Byqth Good','Byth Good'):
            self.assertEqual(local_tie_option(text,.84),'Both Good')
        for text in ('Both responses are good, no clear winner','Byth Goad','With Good'):
            self.assertIsNone(local_tie_option(text,.99))
        self.assertIsNone(local_tie_option('Byth Good',.79))
    def test_actual_dec05_original_proofs_have_no_embedded_identity(self):
        fixture=Path(__file__).parent/'fixtures/dec05_v2_legacy_capture'
        identity=dict(json.loads((fixture/'source_identity.json').read_text()))
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)
            (folder/'identity.json').write_text(json.dumps(identity))
            for name in 'AB':
                proof=json.loads((fixture/('source_'+name+'_playback.json')).read_text())
                self.assertNotIn('identity',proof)
                self.assertEqual(playback_identity(folder,proof),identity)

    def test_missing_embedded_identity_uses_archive_but_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root);identity={'prompt':'16453547','run':'35387'}
            (folder/'identity.json').write_text(json.dumps(list(identity.items())))
            self.assertEqual(playback_identity(folder,{}),identity)
            self.assertEqual(playback_identity(folder,{'identity':identity}),identity)
            with self.assertRaises(RuntimeError):
                playback_identity(folder,{'identity':{**identity,'run':'99999'}})
