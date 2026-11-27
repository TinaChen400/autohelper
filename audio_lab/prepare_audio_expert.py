"""Pinned standard Transformers weights for an independent audio-QA model."""
import json
import argparse
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download

parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['voxtral','dialogue_reward'],default='voxtral');args=parser.parse_args()
repo='mistralai/Voxtral-Mini-3B-2507' if args.model=='voxtral' else 'MYJOKERML/SDiaReward-3B'
destination=Path(__file__).resolve().parent/'models'/('voxtral-mini' if args.model=='voxtral' else 'sdia-reward-3b')
revision=None if args.model=='voxtral' else '0e36b88616a70352c0d913d6b6928f61c78b782e'
info=HfApi().model_info(repo,revision=revision,files_metadata=True)
weights=[f for f in info.siblings if f.rfilename.startswith('model') and f.rfilename.endswith('.safetensors')]
total=sum(f.size or 0 for f in weights)
if not weights or total>16_000_000_000:raise RuntimeError('Unexpected standard checkpoint layout or size')
source={'model':repo,'revision':info.sha,'weight_bytes':total,'license':'Apache-2.0'}
print(json.dumps(source),flush=True)
snapshot_download(repo,revision=info.sha,local_dir=destination,
    allow_patterns=['model*.safetensors','*.json','*.txt','*.jinja','LICENSE*','README.md'],max_workers=3)
(destination/'source.json').write_text(json.dumps(source,indent=2),encoding='utf-8')
print(destination,flush=True)
