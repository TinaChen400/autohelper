"""Independent existing Whisper check of an unexpected audio-perception failure."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.torch_asr import TorchTranscriber,read_wav

ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'artifacts/source_calibration/manifest.json').read_text(encoding='utf-8'))
human=next(row for row in manifest['clips'] if row['label']=='human' and row['split']=='heldout')
engine=TorchTranscriber(device='cpu')
results={}
for name,path in [('known_human',human['path']),('original_B',ROOT/'artifacts/conversation_offline_full/B.wav')]:
    audio,rate=read_wav(path)
    results[name]=engine.transcribe(audio,rate)
    print(name,results[name]['text'],flush=True)
(ROOT/'artifacts/source_calibration/independent_asr.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
