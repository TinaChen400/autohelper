"""Benchmark cache reuse requires identical code, evidence, model and controls."""
import hashlib
from pathlib import Path

FILES=('audio_lab/local_reasoner.py','audio_lab/conversation_evidence.py','audio_lab/grounded_refinement.py')
def provenance(root,model_digest):
 root=Path(root)
 paths=FILES+('artifacts/quality_controls_v1/manifest.json','artifacts/quality_controls_v1/acoustic_evidence.json')
 return {'schema':1,'model_digest':model_digest,
         'sha256':{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths}}
def can_reuse(previous,current):
 return (isinstance(previous,dict) and bool(current.get('model_digest'))
         and previous.get('provenance')==current and previous.get('local_only') is True
         and isinstance(previous.get('pairs'),list))
