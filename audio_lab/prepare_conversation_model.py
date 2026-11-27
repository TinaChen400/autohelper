"""Download the pinned official audio-understanding checkpoint, no remote code."""
import json
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

MODEL = 'Qwen/Qwen2.5-Omni-3B'
REVISION = 'f75b40e3da2003cdd6e1829b1f420ca70797c34e'
DESTINATION = Path(__file__).resolve().parent / 'models' / 'conversation-omni'

if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=['3b','7b'],default='3b')
    args=parser.parse_args()
    if args.variant=='7b':
        MODEL='Qwen/Qwen2.5-Omni-7B'
        REVISION='ae9e1690543ffd5c0221dc27f79834d0294cba00'
        DESTINATION=DESTINATION.with_name('conversation-omni-7b')
    snapshot_download(MODEL, revision=REVISION, local_dir=DESTINATION,
                      allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', 'LICENSE*'],
                      max_workers=3)
    (DESTINATION / 'source.json').write_text(json.dumps(
        {'model': MODEL, 'revision': REVISION}, indent=2), encoding='utf-8')
    print(DESTINATION)
