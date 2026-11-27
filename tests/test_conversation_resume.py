import hashlib,json,tempfile,unittest,wave
from pathlib import Path
from conversation_resume import restore,same_question_source

class ResumeTests(unittest.TestCase):
 def test_resume_hint_is_only_reused_for_its_exact_question(self):
  with tempfile.TemporaryDirectory() as tmp:
   source=Path(tmp);identity=[['prompt','123'],['run','456']]
   (source/'identity.json').write_text(json.dumps(identity),encoding='utf-8')
   self.assertEqual(same_question_source(source,identity),source)
   for current in ([['prompt','124'],['run','456']], [['prompt','123'],['run','457']], [], [['prompt','123']]):
    self.assertIsNone(same_question_source(source,current))
   (source/'identity.json').write_text('broken',encoding='utf-8')
   self.assertIsNone(same_question_source(source,identity))
 def test_completed_replay_requires_exact_range_and_a_fresh_origin(self):
  from types import SimpleNamespace
  from conversation_resume import restore_completed_replays
  from conversation_listening import Replay
  from conversation_replay import ReplayDriver
  action=Replay('A_short','A','short',0,7,'opening_comparison')
  for values,expected in (([0,3,7],True),([4,6,7],False),([0,5,2,7],False)):
   with self.subTest(values=values):
    driver=ReplayDriver(SimpleNamespace(),[action])
    old={**action.to_dict(),'verified_end':7,'readings':[{'current':value} for value in values]}
    result=restore_completed_replays(driver,{'completed':[old]},{'A':77})
    self.assertEqual(bool(result),expected)
 def test_same_identity_complete_audio_and_matching_model_hashes_are_required(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);source=root/'source';source.mkdir();destination=root/'destination';destination.mkdir()
   write=lambda name,data:(source/name).write_text(json.dumps(data),encoding='utf-8')
   identity=[['prompt','123'],['run','456']];write('identity.json',identity);hashes={}
   for name in ('A','B'):
    path=source/(name+'.wav')
    with wave.open(str(path),'wb') as audio:
     audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(8000);audio.writeframes(b'\x01\x00'*8000)
    hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    write(name+'_playback.json',{'complete_playback_observed':True,'expected_seconds':1,
          'readings':[{'current':0,'total':1},{'current':1,'total':1}]})
   write('conversation_review.json',{'audio_sha256':hashes,'validated_for_live_auto_submit':True})
   for change in ('identity','length','hash','missing_start'):
    with self.subTest(change=change):
     if change=='hash':write('conversation_review.json',{'audio_sha256':{**hashes,'B':'wrong'}})
     if change=='missing_start':write('A_playback.json',{'complete_playback_observed':True,'expected_seconds':1,'readings':[]})
     with self.assertRaises(RuntimeError):restore(source,destination,[['prompt','other']] if change=='identity' else identity,{'A':2 if change=='length' else 1,'B':1})
     write('conversation_review.json',{'audio_sha256':hashes,'validated_for_live_auto_submit':True})
   write('A_playback.json',{'complete_playback_observed':True,'expected_seconds':1,'readings':[{'current':0,'total':1},{'current':1,'total':1}]})
   result=restore(source,destination,identity,{'A':1,'B':1})
   self.assertFalse(result['automatic_submission_allowed'])
   self.assertFalse(json.loads((destination/'conversation_review.json').read_text())['validated_for_live_auto_submit'])
   write('agent_submit_authorization.json',{'current_question_only':True})
   unused=root/'unused_approval';unused.mkdir()
   restore(source,unused,identity,{'A':1,'B':1})
   self.assertTrue((unused/'agent_submit_authorization.json').exists())
   write('agent_submit_consumed.json',{})
   consumed=root/'consumed_approval';consumed.mkdir()
   restore(source,consumed,identity,{'A':1,'B':1})
   self.assertFalse((consumed/'agent_submit_authorization.json').exists())
