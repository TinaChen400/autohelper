"""Extract actual speaker/delivery features for controls; no labels to evaluator."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.conversation_judge import audio_input
from audio_lab.dialogue_turns import segment
from audio_lab.delivery_features import measure
from audio_lab.durable_io import write_json

folder=ROOT/'artifacts/quality_controls_v1'
e=json.loads((folder/'acoustic_evidence.json').read_text(encoding='utf-8'));e['conversation_context']={}
out=ROOT/'artifacts/independent_assessment_audit/control_context_evidence.json'
for name,activity in e['acoustic_observations'].items():
    audio=audio_input(folder/(name+'.wav'))
    try:
        turns=segment(audio)
        context={'estimated_turns':turns,'delivery_measurements':measure(audio,turns['turns'],activity['speech_activity'])}
    except (ValueError,RuntimeError) as exc:context={'speaker_estimation_error':str(exc)}
    e['conversation_context'][name]=context
    write_json(out,e)
    print(name,'context extracted',flush=True)
