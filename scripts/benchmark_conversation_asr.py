"""Benchmark existing local GPU ASR without touching UI or source evidence."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.gpu_runtime import cuda_paths
from audio_lab.torch_asr import TorchTranscriber,read_wav


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    handles=cuda_paths()
    saved=json.loads((args.folder/'acoustic_evidence.json').read_text(encoding='utf-8'))
    started=time.monotonic()
    engine=TorchTranscriber(device='cuda')
    report={'device':engine.device,'load_seconds':time.monotonic()-started,'clips':{},
        'source_modified':False,'ui_operated':False,'precision':'float32'}
    for name in ('A','B'):
        path=args.folder/(name+'.wav')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        audio,rate=read_wav(path)
        began=time.monotonic()
        result=engine.transcribe(audio,rate)
        original=saved['conversation_context'][name]['transcription']
        words=lambda text:re.findall(r"[a-z0-9]+",text.lower())
        before,after=words(original['text']),words(result['text'])
        report['clips'][name]={'seconds':time.monotonic()-began,'result':result,
            'cpu_words':before,'same_words':before==after,
            'word_sequence_similarity':difflib.SequenceMatcher(None,before,after).ratio(),
            'audio_sha256':digest}
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Source recording changed during benchmark')
        print(name,report['clips'][name]['seconds'],report['clips'][name]['same_words'],flush=True)
    report['total_seconds']=time.monotonic()-started
    report['all_words_identical']=all(row['same_words'] for row in report['clips'].values())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('total_seconds',report['total_seconds'],flush=True)


if __name__=='__main__':main()
