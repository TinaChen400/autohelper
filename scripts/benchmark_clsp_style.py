"""Offline candidate benchmark. Similarities are not calibrated judgments."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import hashlib,json,sys,time
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
os.environ['HF_MODULES_CACHE']=str(ROOT/'audio_lab/models/clsp-style/.modules')
sys.path.insert(0,str(ROOT))
import numpy as np
import soundfile as sf
import librosa
import torch
from transformers import AutoModel,AutoConfig,RobertaTokenizer,RobertaConfig
from safetensors.torch import load_file

PAIRS={
 'pace':['A person speaks slowly.','A person speaks rapidly.'],
 'pitch':['A woman speaks in a high-pitched voice.','A woman speaks in a deep low-pitched voice.'],
 'emotion':['A woman speaks with an angry indignant tone.','A woman speaks with a calm neutral tone.'],
 'politeness':['A woman speaks in a sinister, cold and threatening but polite tone.','A woman speaks in a warm, friendly and sincere tone.'],
 'disdain':['A woman speaks with a haughty, dry, disdainful tone.','A woman speaks in a humble, enthusiastic and cheerful tone.'],
 'intonation':['A woman speaks with flat, deadpan and monotonous intonation.','A woman speaks with expressive, animated and rising intonation.'],
 'southern':['A woman speaks English with a Southern American drawl.','A woman speaks English with a standard American accent.'],
 'malay':['A woman speaks English with a Malaysian accent.','A woman speaks English with a standard American accent.'],
 'age':['An elderly woman speaks.','A young woman speaks.'],
}
PARAPHRASES={
 'pace':['The delivery is slow and unhurried.','The delivery is fast and hurried.'],
 'pitch':['Her voice has a very high pitch.','Her voice has a very low pitch.'],
 'emotion':['She sounds furious and annoyed.','She sounds composed and emotionally neutral.'],
 'politeness':['Her courteous words carry a menacing and sinister edge.','Her courteous words sound kind and welcoming.'],
 'disdain':['She sounds contemptuous, superior and disapproving.','She sounds modest, excited and approving.'],
 'intonation':['Her pitch stays level, with a dry deadpan delivery.','Her pitch rises and falls dramatically, with lively delivery.'],
 'southern':['The speaker has a distinctly Southern US accent.','The speaker has a neutral General American accent.'],
 'malay':['The speaker has a Malaysian English accent.','The speaker has a neutral General American accent.'],
 'age':['The speaker sounds like a woman in her seventies.','The speaker sounds like a woman in her twenties.'],
}

def main():
 out=ROOT/'artifacts/clsp_style_20261115';out.mkdir(exist_ok=True)
 dest=ROOT/'audio_lab/models/clsp-style'
 tok_load=RobertaTokenizer.from_pretrained;cfg_load=RobertaConfig.from_pretrained
 def tok(*a,**kw):return tok_load(str(dest/'roberta-tokenizer'),local_files_only=True)
 def cfg(*a,**kw):return cfg_load(str(dest/'roberta-tokenizer'),local_files_only=True)
 torch.set_num_threads(4);torch.manual_seed(0)
 with patch.object(RobertaTokenizer,'from_pretrained',side_effect=tok),patch.object(RobertaConfig,'from_pretrained',side_effect=cfg):
  config=AutoConfig.from_pretrained(str(dest),trust_remote_code=True,local_files_only=True)
  model=AutoModel.from_config(config,trust_remote_code=True)
  model.load_state_dict(load_file(str(dest/'model.safetensors')),strict=True)
  model=model.eval().to('cuda')
 print('loaded',flush=True)
 captions=sum(PAIRS.values(),[])+sum(PARAPHRASES.values(),[])
 with torch.inference_mode():
  _,te,_=model(None,None,captions,freeze_audio_encoder=True,freeze_text_encoder=True)
 def embed(y):
  with torch.inference_mode():
   ae,_,_=model(torch.tensor(y,dtype=torch.float32,device='cuda')[None],torch.tensor([len(y)],device='cuda'),None,freeze_audio_encoder=True,freeze_text_encoder=True)
  return ae.cpu().numpy()[0]
 rows=[];hashes={};embeddings={};repeat_checks=[]
 def score(name,y):
  start=time.monotonic();e=embed(y);embeddings[name]=e
  sims=e@te.cpu().numpy().T
  row={'name':name,'duration':len(y)/16000,'seconds':time.monotonic()-start,'attributes':{}}
  for i,k in enumerate(PAIRS):
   j=2*len(PAIRS)+2*i
   row['attributes'][k]={'positive':float(sims[2*i]),'opposite':float(sims[2*i+1]),'margin':float(sims[2*i]-sims[2*i+1]),'paraphrase_margin':float(sims[j]-sims[j+1])}
  rows.append(row);print(name,row['attributes']['pace']['margin'],flush=True)
 def load(p):
  hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
  y,sr=sf.read(p,dtype='float32');y=y.mean(axis=1) if y.ndim==2 else y
  return librosa.resample(y,orig_sr=sr,target_sr=16000) if sr!=16000 else y
 for session in ['151535_644657','155141_850340']:
  for side in ['A','B']:
   p=ROOT/f'audio_lab/sessions/integrated_session_20261115_{session}/{side}.wav'
   y=load(p);name=session+'_'+side;score(name,y)
   for rnd in range(2):
    e=embed(y);repeat_checks.append({'name':name,'round':rnd+2,'max_embedding_delta':float(np.max(np.abs(e-embeddings[name])))})
   for part,chunk in enumerate(np.array_split(y,3)):score(name+'_part'+str(part+1),chunk)
 y=load(ROOT/'audio_lab/sessions/integrated_session_20261115_153954_180101/B.wav')
 score('original',y);score('gain_quarter',y*.25)
 for rate in [.65,.8,1.25,1.45]:score('rate_'+str(rate),librosa.effects.time_stretch(y,rate=rate))
 for n in [-4,4]:score('pitch_'+str(n),librosa.effects.pitch_shift(y,sr=16000,n_steps=n))
 # Invalid waveforms are checked separately, never interpreted as styles.
 for name,signal in [('silence',np.zeros(160000,dtype=np.float32)),('noise',np.random.default_rng(0).normal(0,.01,160000).astype(np.float32))]:score(name,signal)
 lookup={r['name']:r for r in rows}
 controls=[]
 for slow,fast in [('rate_0.65','rate_1.45'),('rate_0.8','rate_1.25')]:
  a=lookup[slow]['attributes']['pace']['margin'];b=lookup[fast]['attributes']['pace']['margin']
  controls.append({'type':'tempo_order','slow':slow,'fast':fast,'slow_margin':a,'fast_margin':b,'passed':a>b})
 a=lookup['pitch_4']['attributes']['pitch']['margin'];b=lookup['pitch_-4']['attributes']['pitch']['margin']
 controls.append({'type':'pitch_order','high_margin':a,'low_margin':b,'passed':a>b})
 report={'model':'yfyeung/CLSP','captions':PAIRS,'paraphrases':PARAPHRASES,'rows':rows,'repeat_checks':repeat_checks,'controls':controls,'qualified':False,'audio_uploaded':False,'full_audio_coverage':True,'source_sha256':hashes,'sources_unchanged':all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items()),'limitations':['Synthetic transformations validate tempo and pitch only, not emotion, accent or persona correctness.','Cosine similarity and margins are uncalibrated; no automatic Good or Both labels.','Real pairs have no independent human gold labels.','Silence/noise are diagnostic out-of-domain inputs; a style encoder must not decide speech presence.','Malaysian accent captions do not establish compliance with a Malay-language instruction.']}
 (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 np.savez(out/'embeddings.npz',**embeddings)
 print(json.dumps(controls),flush=True)

if __name__=='__main__':main()
