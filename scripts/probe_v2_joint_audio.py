"""One real original-AB audio comparison, no BA or text-only preference vote."""
import sys,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 from audio_lab.gemma_audio_probe import Reviewer
 from audio_lab.audio_device_lock import reserve_audio_gpu
 from audio_lab.durable_io import write_json
 source=Path(sys.argv[1]);target=Path(sys.argv[2]);target.mkdir(parents=True,exist_ok=False)
 began=time.monotonic()
 with reserve_audio_gpu():
  reviewer=Reviewer('nf4');loaded=time.monotonic()
  assert str(reviewer.model.device).startswith('cuda')
  result=reviewer.ask([source/'A.wav',source/'B.wav'],preference_scope='spoken_delivery')
  result.update(identity=json.loads((source/'identity.json').read_text()),
   audio_sha256={n:hashlib.sha256((source/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'},
   order=['A','B'],comparison_count=1,swap_check_performed=False,model_device=str(reviewer.model.device),
   model_source_sha256=hashlib.sha256((ROOT/'audio_lab/models/gemma4-e2b-audio/source.json').read_bytes()).hexdigest(),
   load_seconds=loaded-began,total_seconds=time.monotonic()-began,
   scope='offline real joint audio inference; not an online completion')
  write_json(target/'joint_audio_probe.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
