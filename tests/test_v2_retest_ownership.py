import json,tempfile,unittest,os,hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from v2_retest_ownership import prior_choice,install,ROOT

class RetestOwnershipTests(unittest.TestCase):
 def test_default_does_not_authorize_existing_selection(self):
  self.assertIsNone(prior_choice(SimpleNamespace(),Path('.'),{'selected':'Response B'},False))
 def test_same_question_owned_choice_only_in_no_submit_run(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'identity.json').write_text(json.dumps([['prompt','12345'],['run','54321']]))
   m=SimpleNamespace(v2_owned_retest_form={'identity':{'prompt':'12345','run':'54321'},'previous_choice':'B'})
   row={'selection_state':'selected','selected':'Response B'}
   self.assertEqual(prior_choice(m,p,row,False),'B')
   self.assertIsNone(prior_choice(m,p,row,True))
   self.assertIsNone(prior_choice(m,p,{**row,'selected':'Response A'},False))
   m.v2_owned_retest_form['identity']['prompt']='99999';self.assertIsNone(prior_choice(m,p,row,False))
 def test_input_ownership_is_hash_bound_and_removed_from_model_environment(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
   p=Path(tmp);old=p/'input.json';old.write_text(json.dumps({'identity':[['prompt','12345'],['run','54321']],'text':'Owned input'}))
   data={'identity':{'prompt':'12345','run':'54321'},'previous_choice':'B','previous_text':'Owned input',
      'previous_input_file':str(old),'previous_input_sha256':hashlib.sha256(old.read_bytes()).hexdigest()}
   receipt=p/'receipt.json';receipt.write_text(json.dumps(data));f=SimpleNamespace(submit=False,mouse=SimpleNamespace(),log=lambda *a,**kw:None)
   with patch.dict(os.environ,{'AUTOHELPER_V2_RETEST_OWNED_FORM':str(receipt)}):
    install(f);self.assertNotIn('AUTOHELPER_V2_RETEST_OWNED_FORM',os.environ)
   self.assertEqual(f.mouse.v2_owned_retest_form['previous_choice'],'B')
   self.assertTrue(f.force_fresh_retest)
   old.write_text('changed')
   with patch.dict(os.environ,{'AUTOHELPER_V2_RETEST_OWNED_FORM':str(receipt)}):
    with self.assertRaisesRegex(RuntimeError,'归属凭证不一致'):install(f)
