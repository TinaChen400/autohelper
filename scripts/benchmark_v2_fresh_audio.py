"""Fresh CUDA inference benchmark on retained input, never an online success."""
import os,sys,json,shutil,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_WORKFLOW_V2']='1'
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');args=p.parse_args()
 source=Path(args.source);dest=Path(args.destination);dest.mkdir(parents=True,exist_ok=False)
 for name in ('A.wav','B.wav','identity.json','v2_analysis_observation.json','question_instructions.json'):
  if (source/name).exists():shutil.copy2(source/name,dest/name)
 # This benchmark explicitly forbids note checkpoints, including cross-folder
 # matching. Production new-question checks use distinct question/audio hashes.
 from audio_lab import audio_notes_checkpoint
 audio_notes_checkpoint.load=lambda *a,**k:({'A':[],'B':[]},None)
 from v2_single_comparison import install,uninstall
 from audio_lab.audio_device_lock import reserve_audio_gpu
 from audio_lab.direct_delivery_notes import run
 install();began=time.monotonic()
 try:
  with reserve_audio_gpu():result=run(dest)
 finally:uninstall()
 report={'scope':'offline_fresh_audio_inference_not_online','elapsed_seconds':time.monotonic()-began,
  'state':result['state'],'auxiliary':json.loads((dest/'phrase_interruption_check.json').read_text()),
  'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('audio_lab/direct_delivery_notes.py','v2_audio_policy.py','v2_single_comparison.py')},
  'checkpoint_reuse_disabled':True,'desktop_input_sent':False}
 (dest/'benchmark.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
 if result['state']!='candidate_ready':raise RuntimeError('Fresh benchmark did not produce a valid candidate')
if __name__=='__main__':main()
