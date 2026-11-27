import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.conversation_judge import audio_input
from audio_lab.dialogue_turns import segment
from audio_lab.durable_io import write_json
root=Path(__file__).resolve().parents[1]
report={}
for name in ('A','B'):
    report[name]=segment(audio_input(root/'artifacts/conversation_offline_full'/(name+'.wav')))
    print(name,json.dumps(report[name]),flush=True)
    write_json(root/'artifacts/dialogue_reward_audit/estimated_turns.json',report)
