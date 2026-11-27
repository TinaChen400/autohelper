"""Three offline rounds with gain invariance, held-out captions and partitions."""
from scripts import benchmark_clsp_style as base
import argparse,hashlib,json,time
import numpy as np
import torch
from unittest.mock import patch
from transformers import AutoModel,AutoConfig,RobertaTokenizer,RobertaConfig
from safetensors.torch import load_file
from audio_lab.style_stability import normalize_delivery,partition_bounds,attribute_gate
from audio_lab.task_context import normalize_voice_design

ROOT=base.ROOT
HELDOUT={
 'emotion':['The woman conveys indignation and irritation.','The woman conveys calmness and neutrality.'],
 'politeness':['The delivery mixes formal courtesy with an ominous threat.','The delivery expresses sincere kindness and hospitality.'],
 'disdain':['The woman sounds dismissive and scornful.','The woman sounds respectful and delighted.'],
 'intonation':['The speech is dry and nearly monotone.','The speech is lively with large pitch movements.'],
 'southern':['She speaks with a drawling accent from the American South.','She speaks with a nonregional US accent.'],
 'malay':['Her English pronunciation sounds Malaysian.','Her English pronunciation sounds American.'],
 'age':['An older adult female voice.','A younger adult female voice.'],
}
CATEGORIES={'emotion':['emotion','politeness','disdain'],
            'accent':['southern','malay'],
            'persona_audible_components':['intonation','age']}

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--run-id',choices=['main','cold2','cold3'],default='main');args=parser.parse_args()
 out=ROOT/'artifacts/style_stability_20261115'
 if args.run_id!='main':out=out/args.run_id
 out.mkdir(parents=True,exist_ok=True)
 dest=ROOT/'audio_lab/models/clsp-style';started=time.monotonic()
 torch.set_num_threads(4);torch.manual_seed(0)
 tok=RobertaTokenizer.from_pretrained;cfg=RobertaConfig.from_pretrained
 with patch.object(RobertaTokenizer,'from_pretrained',side_effect=lambda *a,**k:tok(str(dest/'roberta-tokenizer'),local_files_only=True)),patch.object(RobertaConfig,'from_pretrained',side_effect=lambda *a,**k:cfg(str(dest/'roberta-tokenizer'),local_files_only=True)):
  model=AutoModel.from_config(AutoConfig.from_pretrained(str(dest),trust_remote_code=True,local_files_only=True),trust_remote_code=True)
  model.load_state_dict(load_file(str(dest/'model.safetensors')),strict=True)
  model.eval().to('cuda')
 keys=list(HELDOUT);texts=[]
 for pool in [base.PAIRS,base.PARAPHRASES,HELDOUT]:
  for k in keys:texts.extend(pool[k])
 with torch.inference_mode():_,te,_=model(None,None,texts,freeze_audio_encoder=True,freeze_text_encoder=True)
 te=te.cpu().numpy()
 def score(y):
  with torch.inference_mode():
   ae,_,_=model(torch.tensor(y,device='cuda')[None],torch.tensor([len(y)],device='cuda'),None,freeze_audio_encoder=True,freeze_text_encoder=True)
  sims=ae.cpu().numpy()[0]@te.T
  return {k:[float(sims[2*(p*len(keys)+i)]-sims[2*(p*len(keys)+i)+1]) for p in range(3)] for i,k in enumerate(keys)}
 data={};hashes={};annotations=[]
 for s in ['151535_644657','155141_850340']:
  folder=ROOT/f'audio_lab/sessions/integrated_session_20261115_{s}'
  context=normalize_voice_design(json.loads((folder/'task_context.json').read_text(encoding='utf-8')))
  annotations.append({'session':s,'requested_attributes':context.get('voice_style_instructions'),
    'categories':CATEGORIES,'annotation_authority':'prompt_extraction_and_model_measurement_not_human_listening',
    'independent_gold_available':False,'persona_metaphors_scored':False,
    'language_accent_separate':True})
  for side in 'AB':
   p=folder/f'{side}.wav';hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
   y,sr=base.sf.read(p,dtype='float32');y=y.mean(axis=1) if y.ndim==2 else y
   if sr!=16000:y=base.librosa.resample(y,orig_sr=sr,target_sr=16000)
   data[s+'_'+side]=y
 rows=[]
 for rnd,gain in enumerate([1.,.25,.7],1):
  for name,y in data.items():
   raw=y*gain;normalized=normalize_delivery(raw)
   rows.append({'round':rnd,'name':name,'view':'raw_full','bounds':[0,len(y)/16000],'scores':score(raw)})
   rows.append({'round':rnd,'name':name,'view':'normalized_full','bounds':[0,len(y)/16000],'scores':score(normalized)})
   # Each partition is exhaustive. Different segments may carry different emotions.
   for parts in [2,3]:
    for i,(a,b) in enumerate(partition_bounds(len(y),parts)):
     rows.append({'round':rnd,'name':name,'view':f'normalized_{parts}_part{i}',
                  'bounds':[a/16000,b/16000],'scores':score(normalized[a:b])})
   print('round',rnd,name,'completed',flush=True)
  (out/'progress.json').write_text(json.dumps({'completed_round':rnd,'rows':len(rows)}))
 lookup={(r['round'],r['name'],r['view']):r for r in rows};results=[]
 for s in ['151535_644657','155141_850340']:
  attributes={}
  for k in keys:
   full=[];local=[];raw=[]
   for rnd in [1,2,3]:
    for view in ['raw_full','normalized_full']+[f'normalized_{p}_part{i}' for p in [2,3] for i in range(p)]:
     a=lookup[rnd,s+'_A',view]['scores'][k];b=lookup[rnd,s+'_B',view]['scores'][k]
     delta=np.array(a)-b
     (raw if view=='raw_full' else full if view=='normalized_full' else local).extend(delta.tolist())
   gain_drift={}
   for view in ['raw_full','normalized_full']:
    gain_drift[view]=max(abs(lookup[r,s+'_'+side,view]['scores'][k][p]-lookup[1,s+'_'+side,view]['scores'][k][p]) for r in [2,3] for side in 'AB' for p in range(3))
   aggregates=[]
   for rnd in [1,2,3]:
    for parts in [2,3]:
     per_side=[]
     for side in 'AB':
      segments=[lookup[rnd,s+'_'+side,f'normalized_{parts}_part{i}'] for i in range(parts)]
      weights=[r['bounds'][1]-r['bounds'][0] for r in segments]
      per_side.append(np.average([r['scores'][k] for r in segments],axis=0,weights=weights))
     aggregates.extend((per_side[0]-per_side[1]).tolist())
   attributes[k]={'full_deltas':full,'segment_deltas':local,'partition_aggregate_deltas':aggregates,'raw_deltas':raw,'gain_drift':gain_drift,
     'whole_recording_gate':attribute_gate(full),'segment_consistency':attribute_gate(local),
     'full_and_partition_aggregate_gate':attribute_gate(full+aggregates),
     'segment_caveat':'Local emotion can change and equal-time cuts need not align spoken words across A/B. Segment deltas diagnose sensitivity, not local preference or independent gold labels.'}
  results.append({'session':s,'attributes':attributes})
 report={'protocol':'separated-style-stability-v1','rounds':3,'audio_uploaded':False,'native_input_used':False,
  'categories':CATEGORIES,'annotations':annotations,'caption_sets':[base.PAIRS,base.PARAPHRASES,HELDOUT],
  'gain_factors':[1,.25,.7],'normalization':'one global RMS scalar, no local loudness flattening',
  'rows':rows,'results':results,'source_sha256':hashes,
  'sources_unchanged':all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items()),
  'qualified_for_live_decisions':False,'qualified_for_comments':False,'elapsed_seconds':time.monotonic()-started}
 (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print('DONE',len(rows),report['elapsed_seconds'],flush=True)

if __name__=='__main__':main()
