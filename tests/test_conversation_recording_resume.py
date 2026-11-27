import json
from pathlib import Path
import shutil
import tempfile
import unittest
import wave
from conversation_resume import restore_recording,restore_latest_recording,same_question_recording_sources


class RecordingResumeTests(unittest.TestCase):
    def source(self,root,name,identity):
        folder=root/name;folder.mkdir()
        (folder/'identity.json').write_text(json.dumps(identity))
        (folder/'task_variant.json').write_text(json.dumps({'reference_required':['Reference1','Reference2']}))
        with wave.open(str(folder/'Reference1.wav'),'wb') as audio:
            audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(100);audio.writeframes(b'\xc8\x00'*200)
        capture=folder/'capture_Reference1';capture.mkdir()
        shutil.copy2(folder/'Reference1.wav',capture/'whole.wav')
        (capture/'capture_status.json').write_text(json.dumps({'state':'saved','pcm_peak':200}))
        (folder/'Reference1_playback.json').write_text(json.dumps({'complete_playback_observed':True,
            'expected_seconds':2,'readings':[{'current':0,'total':2},{'current':2,'total':2}]}))
        return folder

    def test_restart_automatically_finds_verified_original_without_resume_argument(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);identity=[['prompt','15098141'],['run','27937']]
            old=self.source(root,'20261104_100000',identity)
            bad=self.source(root,'20261104_110000',identity)
            (bad/'Reference1.wav').write_bytes(b'corrupt')
            different=self.source(root,'20261104_120000',[['prompt','15098141'],['run','27938']])
            dest=root/'20261104_130000';dest.mkdir()
            result=restore_latest_recording(root,dest,identity,'Reference1',2,references=('Reference1','Reference2'))
            self.assertEqual(result,old)
            self.assertEqual((dest/'Reference1.wav').read_bytes(),(old/'Reference1.wav').read_bytes())

    def test_submitted_or_wrong_variant_source_is_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);identity=[['prompt','15098141'],['run','27937']]
            old=self.source(root,'20261104_100000',identity)
            (old/'submit_attempt.json').write_text('{}')
            self.assertEqual(same_question_recording_sources(root,identity,references=('Reference1','Reference2')),[])
            (old/'submit_attempt.json').unlink()
            self.assertEqual(same_question_recording_sources(root,identity,references=('Reference1',)),[])

    def test_only_complete_same_question_raw_matching_recording_is_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';source.mkdir();dest=Path(tmp)/'dest';dest.mkdir()
            identity=(('prompt','12345678'),('run','12345'))
            (source/'identity.json').write_text(json.dumps(identity))
            with wave.open(str(source/'A.wav'),'wb') as audio:
                audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(100)
                audio.writeframes(b'\xc8\x00'*200)
            capture=source/'capture_A';capture.mkdir()
            shutil.copy2(source/'A.wav',capture/'whole.wav')
            (capture/'capture_status.json').write_text(json.dumps({'state':'saved','pcm_peak':200}))
            (source/'A_playback.json').write_text(json.dumps({'complete_playback_observed':True,
                'expected_seconds':2,'readings':[{'current':0,'total':2},{'current':2,'total':2}]}))
            self.assertFalse(restore_recording(source,dest,(('prompt','99999999'),),'A',2))
            self.assertFalse(restore_recording(source,dest,identity,'A',3))
            self.assertFalse(restore_recording(source,dest,identity,'B',2))
            self.assertFalse((dest/'A.wav').exists())
            self.assertTrue(restore_recording(source,dest,identity,'A',2))
            self.assertEqual((dest/'A.wav').read_bytes(),(source/'A.wav').read_bytes())
            (source/'A.wav').write_bytes((source/'A.wav').read_bytes()+b'changed')
            self.assertFalse(restore_recording(source,dest,identity,'A',2))


if __name__=='__main__':unittest.main()
