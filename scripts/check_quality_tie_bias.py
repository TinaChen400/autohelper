"""Test whether Both Good quality output reacts to clear signal damage."""
import hashlib,json,sys,wave
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 import numpy as np
 from audio_lab.torch_asr import read_wav
 from audio_lab.evaluate_clips import score_quality
 from audio_lab.decision_engine import audio_metrics,quality_candidate
 from audio_lab.durable_io import write_json
 source=ROOT/'audio_lab/sessions/integrated_session_20261115_153954_180101/B.wav'
 original=hashlib.sha256(source.read_bytes()).hexdigest();audio,rate=read_wav(source)
 out=ROOT/'artifacts/quality_tie_bias_20261115';out.mkdir(exist_ok=True)
 rng=np.random.default_rng(20261115)
 noisy=np.clip(audio+rng.normal(0,.20,len(audio)),-1,1)
 variants={'identical':(audio,audio),'noisy':(audio,noisy),
           'clipped':(audio,np.clip(audio*30,-1,1)),'both_noisy':(noisy,noisy)}
 rows=[]
 for name,(first,damaged) in variants.items():
  folder=out/name;folder.mkdir(exist_ok=True)
  for n,x in [('A',first),('B',damaged)]:
   with wave.open(str(folder/(n+'.wav')),'wb') as stream:
    stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(rate)
    stream.writeframes(np.round(np.clip(x,-1,1)*32767).astype('<i2').tobytes())
  report={'quality':{},'timings':{}}
  score_quality({'A':(first,rate),'B':(damaged,rate)},report,lambda:None)
  metrics={n:audio_metrics(folder/(n+'.wav')) for n in 'AB'}
  result,severity=quality_candidate(report['quality'],metrics)
  reverse,_=quality_candidate({'A':report['quality']['B'],'B':report['quality']['A']},{'A':metrics['B'],'B':metrics['A']})
  choice=result['judgment'];mapped={'A':'B','B':'A'}.get(reverse['judgment'],reverse['judgment'])
  row={'case':name,'choice':choice,'swapped_mapped':mapped,'quality':report['quality'],'severity':severity,
       'passed':choice==mapped and choice==('Both Good' if name=='identical' else 'Both Bad' if name=='both_noisy' else 'A')}
  rows.append(row);print(name,choice,row['passed'],flush=True)
 write_json(out/'report.json',{'cases':rows,'all_passed':all(r['passed'] for r in rows),
   'source_unchanged':hashlib.sha256(source.read_bytes()).hexdigest()==original,'native_input_sent':False,
   'scope':'clear quality interventions, not emotional delivery or general human preference accuracy'})


if __name__=='__main__':main()
