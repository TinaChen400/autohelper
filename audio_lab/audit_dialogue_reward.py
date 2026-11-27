"""Independent joint-dialogue reward controls, no operator choices loaded."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audio_lab.conversation_judge import audio_input
from audio_lab.dialogue_reward import DialogueScorer
from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'artifacts/dialogue_reward_audit';folder.mkdir(exist_ok=True)
clips={n:audio_input(ROOT/'artifacts/conversation_offline_full'/(n+'.wav')) for n in ('A','B')}
b=clips['B']
clips.update(B_gain_half=b*.5,B_clipped=(np.clip(b*12,-.25,.25)*2).astype(np.float32),
    B_gapped=np.concatenate([part for start in range(0,len(b),12800)
        for part in (b[start:start+12800],np.zeros(12800,np.float32))]),
    noise=np.random.default_rng(42).normal(0,.1,len(b)).astype(np.float32))
engine=DialogueScorer()
report={'runtime':engine.runtime,'scores':{},'reference_labels_used':False,'real_ui_operated':False,
    'limitation':'One scalar joint reward does not establish each of the three website preferences.'}
for name,audio in clips.items():
    report['scores'][name]=engine.score_audio(audio)
    print(name,report['scores'][name],flush=True)
    write_json(folder/'report.json',report)
