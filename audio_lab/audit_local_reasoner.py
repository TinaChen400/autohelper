"""Loopback-only combined evidence controls; no raw audio leaves this machine."""
import json
import argparse
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.local_reasoner import compare
from audio_lab.conversation_evidence import note
from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--model',default='qwen3:8b',choices=['qwen2.5:14b','qwen3:8b','deepseek-r1:14b']);args=parser.parse_args()
folder=ROOT/'artifacts/local_reasoner_audit'/(args.model.replace(':','_')+'_'+datetime.now().strftime('%H%M%S'));folder.mkdir(parents=True,exist_ok=True)
evidence=json.loads((ROOT/'artifacts/acoustic_evidence_audit/report.json').read_text(encoding='utf-8'))
evidence['durations']={'A':28.45,'B':28.5,'B_gapped':57.3,'B_clipped':28.5}
report={'controls':{},'reference_labels_used':False,'local_only':True,'raw_audio_transmitted':False}
for damaged in ('B_gapped','B_clipped'):
    report['controls'][damaged]={}
    for name,order in (('original_first',('B',damaged)),('original_second',(damaged,'B'))):
        result=compare({'measured_audio_evidence':note(evidence,order)},model=args.model,keep_alive='5m')
        report['controls'][damaged][name]=result
        print(damaged,name,json.dumps(result,ensure_ascii=True),flush=True)
        write_json(folder/'report.json',report)
try:
    from audio_lab.local_reasoner import request,MODEL
    request('/api/generate',{'model':args.model,'keep_alive':0,'stream':False})
finally:write_json(folder/'report.json',report)
