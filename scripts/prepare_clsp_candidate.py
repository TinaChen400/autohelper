"""Pinned upstream CLSP files; inspect source before any model execution."""
import argparse,hashlib,json,os,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--weights',action='store_true');args=parser.parse_args()
 os.environ['HF_HUB_DISABLE_XET']='1'
 from huggingface_hub import HfApi,hf_hub_download
 dest=ROOT/'audio_lab/models/clsp-style';dest.mkdir(exist_ok=True)
 receipt=dest/'source.json'
 prior=json.loads(receipt.read_text()) if receipt.exists() else {}
 repo='yfyeung/CLSP';info=HfApi().model_info(repo,revision=prior.get('revision'),files_metadata=True)
 required=['config.json','configuration_clsp.py','modeling_clsp.py','modular_clsp.py','zipformer2.py','README.md']
 if args.weights:required.append('model.safetensors')
 rows={f.rfilename:f for f in info.siblings}
 needed=sum(rows[n].size or 0 for n in required if not (dest/n).exists())
 if shutil.disk_usage(dest).free<needed+1024**3:raise RuntimeError('Insufficient free disk for model plus 1 GiB reserve')
 saved=[]
 for name in required:
  path=Path(hf_hub_download(repo,name,revision=info.sha,local_dir=dest))
  h=hashlib.sha256()
  with path.open('rb') as stream:
   for chunk in iter(lambda:stream.read(8*1024**2),b''):h.update(chunk)
  expected=getattr(rows[name].lfs,'sha256',None) if rows[name].lfs else None
  if expected and h.hexdigest()!=expected:raise ValueError('Upstream file checksum mismatch')
  saved.append({'file':name,'bytes':path.stat().st_size,'sha256':h.hexdigest(),'upstream_lfs_sha256':expected})
  print(name,path.stat().st_size,flush=True)
 receipt.write_text(json.dumps({'model':repo,'revision':info.sha,'license':'apache-2.0','files':saved,'qualified':False,
        'source_review_required_before_execution':True,'audio_uploaded':False},indent=2),encoding='utf-8')
 if args.weights:
  text_repo='FacebookAI/roberta-base';text_info=HfApi().model_info(text_repo)
  text_dir=dest/'roberta-tokenizer';text_dir.mkdir(exist_ok=True)
  for name in ['config.json','vocab.json','merges.txt','tokenizer.json','tokenizer_config.json']:
   hf_hub_download(text_repo,name,revision=text_info.sha,local_dir=text_dir)
  metadata=json.loads(receipt.read_text());metadata['tokenizer']={'repo':text_repo,'revision':text_info.sha,'directory':'roberta-tokenizer'}
  receipt.write_text(json.dumps(metadata,indent=2),encoding='utf-8')


if __name__=='__main__':main()
