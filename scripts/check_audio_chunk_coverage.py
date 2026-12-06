"""Verify variable-length chunk coverage, not listening/quality or a model vote."""
import sys,json,math,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 import numpy as np,soundfile as sf
 from audio_lab.gemma_audio_probe import chunks
 rows=[]
 def check(path,label):
  info=sf.info(path);parts=chunks(path);expected=math.ceil(info.frames*16000/info.samplerate)
  assert parts and parts[0][0]==0
  assert sum(len(p[2]) for p in parts)==expected
  assert abs(parts[-1][1]-expected/16000)<1e-8
  assert all(abs(a[1]-b[0])<1e-8 for a,b in zip(parts,parts[1:]))
  assert all(0<end-start<=27+1e-8 for start,end,_ in parts)
  rows.append({'case':label,'recording_seconds':info.frames/info.samplerate,'sample_rate':info.samplerate,
   'chunks':[{'start':start,'end':end,'samples':len(audio)} for start,end,audio in parts],
   'all_resampled_samples_preserved':True,'model_inference_run':False})
 with tempfile.TemporaryDirectory(prefix='v2_chunk_coverage_') as temp:
  for duration,rate in [(3,16000),(20,16000),(60,16000),(90,16000),(131,16000),(27.4,48000),(54.2,44100)]:
   path=Path(temp)/f'{duration}_{rate}.wav';t=np.arange(round(duration*rate),dtype=np.float32)/rate
   sf.write(path,.1*np.sin(2*np.pi*220*t),rate,subtype='FLOAT');check(path,'synthetic coverage test')
 for n in 'AB':check(ROOT/'artifacts/conversation_auto/20261206_091448_696568'/(n+'.wav'),'current actual '+n)
 report={'passed':True,'scope':'sample coverage and variable lengths only; synthetic tests are not speech evidence or judgments',
  'fixed_recording_length':False,'chunk_limit_seconds':27,'cases':rows}
 (ROOT/'artifacts/dec06_audio_chunk_coverage.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({'passed':True,'cases':len(rows),'actual_chunks':{r['case']:[round(c['end']-c['start'],3) for c in r['chunks']] for r in rows[-2:]}}))
if __name__=='__main__':main()
