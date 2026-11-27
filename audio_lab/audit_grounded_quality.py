"""Composite evaluator control test; raw-audio-only failures stay preserved."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audio_lab.conversation_judge import audio_input
from audio_lab.conversation_evidence import note
from audio_lab.conversation_review import make_reviewer,parse_choice,CRITERIA,PAIR_CHOICES,np_noise
from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'artifacts/grounded_quality_audit';folder.mkdir(exist_ok=True)
evidence=json.loads((ROOT/'artifacts/acoustic_evidence_audit/report.json').read_text(encoding='utf-8'))
b=audio_input(ROOT/'artifacts/conversation_offline_full/B.wav')
clips={'B':b,'B_clipped':(np.clip(b*12,-.25,.25)*2).astype(np.float32),
    'B_gapped':np.concatenate([part for start in range(0,len(b),12800)
        for part in (b[start:start+12800],np.zeros(12800,np.float32))])}
evidence['durations']={name:len(x)/16000 for name,x in clips.items()}
engine=make_reviewer(folder,'voxtral')
report={'controls':{},'reference_labels_used':False,'source_recordings_uploaded':False,
        'scope':'local_composite_audio_and_measured_evidence_evaluator','human_preference_accuracy_measured':False}
for key,criterion in CRITERIA.items():
    damaged='B_clipped' if key=='overall' else 'B_gapped'
    prompt=criterion+' Options: A, B, Both Good, Both Bad, Unknown.'
    first=engine.ask(key+'_clean_first',[b,clips[damaged]],prompt+note(evidence,('B',damaged)))
    second=engine.ask(key+'_clean_second',[clips[damaged],b],prompt+note(evidence,(damaged,'B')))
    report['controls'][key]={'forward':parse_choice(first,PAIR_CHOICES),'reverse':parse_choice(second,PAIR_CHOICES),
        'passed':parse_choice(first,PAIR_CHOICES)=='A' and parse_choice(second,PAIR_CHOICES)=='B'}
    write_json(folder/'report.json',report)
noise=np_noise(len(b));prompt='Which recording contains coherent speech rather than noise? Options: A, B, Unknown.'
first=engine.ask('speech_first',[b,noise],prompt);second=engine.ask('speech_second',[noise,b],prompt)
report['auditory_both_orders_passed']=parse_choice(first,('A','B','Unknown'))=='A' and parse_choice(second,('A','B','Unknown'))=='B'
report['all_criteria_passed']=all(v['passed'] for v in report['controls'].values())
write_json(folder/'report.json',report);print(json.dumps(report,indent=2))
