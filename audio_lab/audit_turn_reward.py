"""Check trained-format multi-turn rewards, including loudness-matched controls."""
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audio_lab.conversation_judge import audio_input
from audio_lab.dialogue_reward import DialogueScorer
from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'artifacts/dialogue_reward_audit'
turns=json.loads((folder/'estimated_turns.json').read_text(encoding='utf-8'))
clips={n:audio_input(ROOT/'artifacts/conversation_offline_full'/(n+'.wav')) for n in ('A','B')}
cases={name:(x,turns[name]['turns']) for name,x in clips.items()}
b=clips['B'];rms=lambda x:float(np.sqrt(np.mean(x*x)))
clipped=(np.clip(b*12,-.25,.25)*2).astype(np.float32)
clipped*=rms(b)/rms(clipped)
cases['B_clipped_equal_rms']=(clipped,turns['B']['turns'])
cases['B_gain_half']=(b*.5,turns['B']['turns'])
gapped=np.concatenate([part for start in range(0,len(b),12800)
    for part in (b[start:start+12800],np.zeros(12800,np.float32))])
gap_turns=copy.deepcopy(turns['B']['turns'])
for i,row in enumerate(gap_turns):
    row['start']=row['start']+.8*np.floor(row['start']/.8)
    row['end']=gap_turns[i+1]['start']+.8*np.floor(gap_turns[i+1]['start']/.8) if i+1<len(gap_turns) else len(gapped)/16000
cases['B_gapped']=(gapped,gap_turns)
cases['noise']=(np.random.default_rng(42).normal(0,rms(b),len(b)).astype(np.float32),turns['B']['turns'])
engine=DialogueScorer()
report={'runtime':engine.runtime,'scores':{},'reference_labels_used':False,'real_ui_operated':False,
        'turns_are_estimated':True,'control_clipping_rms_matched':True}
for name,(audio,rows) in cases.items():
    report['scores'][name]=engine.score_turns(audio,rows)
    print(name,report['scores'][name],flush=True);write_json(folder/'turn_report.json',report)
