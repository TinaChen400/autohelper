"""Local GPU evaluation of saved audio and derived tempo controls. No UI."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['3b','7b','gemma4-e4b'],default='3b')
    parser.add_argument('--grounded',action='store_true')
    args=parser.parse_args()
    import torch
    import librosa
    from audio_lab.conversation_review import AudioReviewer
    from audio_lab.conversation_judge import audio_input
    from audio_lab.style_review import review_pair,review_saved,tempo_evidence
    from audio_lab.durable_io import write_json
    output=ROOT/'artifacts'/('style_gpu_20261115_'+args.model+('_grounded' if args.grounded else ''))
    output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    report={'model':args.model,'device':'cuda','torch':torch.__version__,
            'gpu':torch.cuda.get_device_name(0),'window_input_sent':False,
            'security_settings_changed':False,'automatic_submission_qualified':False,'controls':[]}
    base=ROOT/'artifacts/localized_delivery_controls_20261030/midphrase/B.wav'
    audio=audio_input(base)
    # DSP transformations of the saved speech, not generated preference labels.
    slow=librosa.effects.time_stretch(audio,rate=.65)
    fast=librosa.effects.time_stretch(audio,rate=1.45)
    if args.model=='gemma4-e4b':
        from audio_lab.style_review import GemmaStyleReviewer
        engine=GemmaStyleReviewer(output/'model')
    else:engine=AudioReviewer(output/'model',args.model,evidence_first=False,precision='bf16')
    report['model_load_seconds']=time.monotonic()-started
    for name,spec,a,b,expected in [
        ('slow','Speak very slowly and deliberately, with a relaxed speaking pace.',slow,fast,'A'),
        ('fast','Speak very quickly and briskly, with a rapid speaking pace.',slow,fast,'B'),
        ('identical','Speak naturally at a comfortable pace.',audio,audio,None)]:
        # All controls derive from the same saved utterance; no guessed ASR.
        measurements=tempo_evidence({'A':a,'B':b}) if args.grounded else None
        result=review_pair(engine,{'A':a,'B':b},spec,name,measurements)
        result.update(case=name,expected=expected,passed=(result['judgment']==expected if expected else result['judgment'] not in ('A','B')))
        report['controls'].append(result)
        write_json(output/'report.json',report)
    folder=ROOT/'audio_lab/sessions/integrated_session_20261115_155141_850340'
    hashes={n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in ('A.wav','B.wav','task_context.json')}
    report['saved_voice_design']=review_saved(folder,engine,args.grounded)
    report['source_unchanged']=all(hashlib.sha256((folder/n).read_bytes()).hexdigest()==v for n,v in hashes.items())
    report['all_controls_passed']=all(c['passed'] for c in report['controls'])
    report['human_preference_accuracy_measured']=False
    report['seconds']=time.monotonic()-started
    write_json(output/'report.json',report)
    print(json.dumps({k:report[k] for k in ('all_controls_passed','source_unchanged','seconds')}),flush=True)


if __name__=='__main__':main()
