import json,tempfile,hashlib,wave,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from v2_recovery_source import select,retain,records
from conversation_v2 import ConversationV2

IDENT={'prompt':'16453988','run':'35933'}
def saved(root,name,players='AB',identity=IDENT):
    path=root/name;path.mkdir();(path/'identity.json').write_text(json.dumps(identity))
    for n in players:
        wav=path/(n+'.wav')
        with wave.open(str(wav),'wb') as f:f.setparams((1,2,8000,0,'NONE','not compressed'));f.writeframes(b'\x01\x00'*8000)
        (path/(n+'_playback.json')).write_text(json.dumps({'identity':identity,'expected_seconds':1,
         'audio_sha256':hashlib.sha256(wav.read_bytes()).hexdigest()}))
    return path

class RecoverySourceTests(unittest.TestCase):
 def test_empty_failed_attempt_cannot_replace_previous_pair(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);good=saved(root,'good');empty=root/'empty';empty.mkdir()
   flow=SimpleNamespace(folder=empty,identity=(),capture_resume_source=good,log=Mock());app=SimpleNamespace()
   self.assertEqual(retain(app,flow),good);self.assertEqual(app.conversation_capture_resume_folder,good)
   self.assertIsNone(app.conversation_resume_folder)
 def test_pair_beats_new_partial_and_new_question_never_uses_old_pair(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);good=saved(root,'good');partial=saved(root,'partial','A')
   flow=SimpleNamespace(folder=partial,identity=IDENT,capture_resume_source=good)
   self.assertEqual(select(flow),good)
   flow.identity={'prompt':'16453989','run':'35933'}
   self.assertIsNone(select(flow))
 def test_corrupt_hash_missing_proof_and_submitted_are_not_candidates(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);path=saved(root,'good')
   (path/'A.wav').write_bytes(b'changed' * 20)
   self.assertEqual(set(records(path,IDENT)),{'B'})
   (path/'B_playback.json').unlink();self.assertFalse(records(path,IDENT))
   other=saved(root,'submitted');(other/'submit_attempt.json').write_text('{}')
   self.assertFalse(records(other,IDENT))
 def test_invalid_hint_can_find_real_same_question_archive(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);good=saved(root,'20261207_good');empty=root/'20261207_empty';empty.mkdir()
   flow=SimpleNamespace(folder=empty,identity=IDENT,capture_resume_source=root/'absent')
   self.assertEqual(select(flow,search=True,require_pair=True),good)
 def test_missing_capture_uses_normal_capture_without_reading_nonexistent_proof(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);flow=ConversationV2.__new__(ConversationV2)
   flow.folder=root;flow.identity=IDENT;flow.capture_resume_source=root/'missing'
   flow.log=Mock();flow.ensure_listening_started=Mock(return_value='normal capture')
   self.assertEqual(flow.complete_resume_page_playback(None),'normal capture')
   self.assertIsNone(flow.capture_resume_source);flow.ensure_listening_started.assert_called_once_with(None)
 def test_partial_capture_is_kept_but_cannot_claim_both_saved_totals(self):
  from conversation_auto import ConversationAuto
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);partial=saved(root,'partial','A');dest=root/'current';dest.mkdir()
   flow=ConversationV2.__new__(ConversationV2);flow.folder=dest;flow.identity=IDENT
   flow.capture_resume_source=partial;flow.log=Mock()
   with patch.object(ConversationAuto,'complete_resume_page_playback',return_value='normal page check') as parent:
    self.assertEqual(flow.complete_resume_page_playback(('image',[],{})),'normal page check')
   self.assertEqual(flow.capture_resume_source,partial);parent.assert_called_once()
 def test_bound_ready_result_beats_new_capture_only_attempt(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);ready=saved(root,'ready');new=saved(root,'new')
   flow=SimpleNamespace(folder=new,identity=IDENT,capture_resume_source=ready,log=Mock());app=SimpleNamespace()
   with patch('v2_recovery_source.ready_review',side_effect=lambda p:Path(p)==ready):
    self.assertEqual(retain(app,flow),ready)
   self.assertEqual(app.conversation_resume_folder,ready);self.assertIsNone(app.conversation_capture_resume_folder)
 def test_explicit_fresh_retest_does_not_discover_archive(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);saved(root,'archive');new=root/'current';new.mkdir()
   flow=SimpleNamespace(folder=new,identity=IDENT,force_fresh_retest=True)
   self.assertIsNone(select(flow,search=True))
 def test_continue_button_uses_retained_source_not_empty_last_attempt(self):
  from v2_controls import resume,retained_question
  from task_modes import CONVERSATION
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);good=saved(root,'good');empty=root/'empty';empty.mkdir()
   mode=Mock();mode.get.return_value=CONVERSATION
   app=SimpleNamespace(task_mode=mode,task_future=None,local_work_pending=lambda:False,status=Mock(),continue_round=Mock(),
     conversation_workflow=SimpleNamespace(folder=empty,identity=IDENT),conversation_capture_resume_folder=good)
   self.assertTrue(retained_question(app))
   with patch('task_modes.route_selected_mode',return_value=True) as route:resume(app)
   route.assert_called_once_with(app);app.continue_round.assert_not_called()
   self.assertEqual(app.conversation_capture_resume_folder,good)
