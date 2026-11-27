"""Only download the missing pinned source detectors, not installed models."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT=Path(__file__).resolve().parent/'models'/'source-detectors'
SPECS=[
    ('pella','Sadanie/pellav2-audio-deepfake-detector','29daea8b04acf2d3f11d1d0da6b01c17fc8a1e4b',['pellav2_detector.pt','config.json','LICENSE*']),
    ('xlsr','Gustking/wav2vec2-large-xlsr-deepfake-audio-classification','f7050b586236dc910d1157f430def2d0647b02b4',['model.safetensors','config.json','preprocessor_config.json','LICENSE*']),
    ('pella-backbone-config','facebook/w2v-bert-2.0','da985ba0987f70aaeb84a80f2851cfac8c697a7b',['config.json'])
]

if __name__=='__main__':
    for name,repo,revision,patterns in SPECS:
        folder=ROOT/name
        snapshot_download(repo,revision=revision,local_dir=folder,allow_patterns=patterns,max_workers=2)
        (folder/'source.json').write_text(json.dumps({'repo':repo,'revision':revision}),encoding='utf-8')
        print(name+' ready',flush=True)
