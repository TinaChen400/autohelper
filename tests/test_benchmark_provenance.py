import copy,tempfile,unittest
from pathlib import Path
from audio_lab.benchmark_provenance import FILES,provenance,can_reuse
class ProvenanceTests(unittest.TestCase):
 def test_legacy_report_and_changed_model_are_not_reused(self):
  current={'schema':1,'model_digest':'new','sha256':{'x':'y'}}
  self.assertFalse(can_reuse({'pairs':[1],'local_only':True},current))
  previous={'pairs':[1],'local_only':True,'provenance':copy.deepcopy(current)}
  self.assertTrue(can_reuse(previous,current))
  previous['provenance']['model_digest']='old';self.assertFalse(can_reuse(previous,current))
 def test_changed_helper_or_evidence_invalidates_cache(self):
  with tempfile.TemporaryDirectory() as temporary:
   root=Path(temporary)
   paths=FILES+('artifacts/quality_controls_v1/manifest.json','artifacts/quality_controls_v1/acoustic_evidence.json')
   for path in paths:
    target=root/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(path)
   baseline=provenance(root,'fixed');previous={'pairs':[],'local_only':True,'provenance':baseline}
   self.assertTrue(can_reuse(previous,provenance(root,'fixed')))
   (root/'audio_lab/conversation_evidence.py').write_text('changed')
   self.assertFalse(can_reuse(previous,provenance(root,'fixed')))
if __name__=='__main__':unittest.main()
