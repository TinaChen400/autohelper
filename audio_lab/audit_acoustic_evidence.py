"""Inspect local acoustic models on originals and same-content degradations."""
import json
import argparse
import hashlib
import os
from pathlib import Path
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audio_lab.conversation_judge import audio_input
from audio_lab.source_activity import speech_evidence

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'audio_lab'
os.environ['HF_HOME']=str(LAB/'models/utmos-hf')
os.environ['TORCH_HOME']=str(LAB/'models/utmos-torch')
os.environ['HF_HUB_OFFLINE']='1'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path)
    parser.add_argument('--originals-only',action='store_true');parser.add_argument('--all-clips',action='store_true')
    parser.add_argument('--with-conversation-context',action='store_true')
    parser.add_argument('--asr-device',choices=('cpu','auto','cuda'),default='cpu')
    args=parser.parse_args()
    import torch
    import utmosv2
    from huggingface_hub import hf_hub_download
    from audio_lab.evaluate_clips import score_quality
    folder=args.folder or ROOT/'artifacts/acoustic_evidence_audit';folder.mkdir(exist_ok=True)
    source=args.folder or ROOT/'artifacts/conversation_offline_full'
    names=[p.stem for p in sorted(source.glob('*.wav'))] if args.all_clips else ('A','B')
    clips={name:audio_input(source/(name+'.wav')) for name in names}
    if not args.originals_only and not args.all_clips:
        b=clips['B']
        clips['B_gapped']=np.concatenate([part for start in range(0,len(b),12800)
            for part in (b[start:start+12800],np.zeros(12800,np.float32))])
        clips['B_clipped']=(np.clip(b*12,-.25,.25)*2).astype(np.float32)
    report={'state':'collecting','quality':{},'timings':{},'models':{},'acoustic_observations':{},'utmos':{},
        'durations':{name:len(x)/16000 for name,x in clips.items()},
        'audio_sha256':{name:hashlib.sha256((source/(name+'.wav')).read_bytes()).hexdigest() for name in names},
        'source_recordings_modified':False,'source_recordings_uploaded':False,'real_ui_operated':False,
        'limit':'Acoustic MOS and speech gaps do not establish conversational responsiveness, source authenticity, or a correct task preference.'}
    def save():
        from audio_lab.durable_io import write_json
        write_json(folder/('acoustic_evidence.json' if args.folder else 'report.json'),report)
    for name,x in clips.items():
        activity=speech_evidence(x);regions=activity['regions']
        gaps=[regions[i+1]['start']-r['end'] for i,r in enumerate(regions[:-1])]
        peak=float(np.max(np.abs(x)))
        report['acoustic_observations'][name]={'speech_activity':activity,
            'internal_gap_count':len(gaps),'internal_gap_total_seconds':sum(gaps),
            'max_internal_gap_seconds':max(gaps,default=0.),
            'near_peak_fraction':float(np.mean(np.abs(x)>=peak*.999)) if peak else 0.}
    score_quality({n:(x,16000) for n,x in clips.items()},report,save)
    torch.set_num_threads(4)
    checkpoint=hf_hub_download('sarulab-speech/UTMOSv2','fold0_s42_best_model.pth',local_files_only=True)
    model=utmosv2.create_model(pretrained=True,checkpoint_path=checkpoint,device='cpu')
    for name,x in clips.items():
        began=time.monotonic();random.seed(42);np.random.seed(42);torch.manual_seed(42)
        result=model.predict(data=x,sr=16000,device='cpu',num_workers=0,num_repetitions=3,
            remove_silent_section=False,verbose=False)
        report['utmos'][name]={'score':float(np.asarray(result).reshape(-1)[0]),'seconds':time.monotonic()-began}
        print(name,report['utmos'][name],flush=True);save()
    report['models']['naturalness']='local_UTMOSv2_fold0_seed42_three_repetitions'
    if args.with_conversation_context:
        from audio_lab.torch_asr import TorchTranscriber
        from audio_lab.dialogue_turns import segment
        from audio_lab.delivery_features import measure
        transcriber=TorchTranscriber(device=args.asr_device)
        report['conversation_context']={}
        for name,x in clips.items():
            context={'transcription':transcriber.transcribe(x,16000)}
            try:
                try:context['estimated_turns']=segment(x,device=transcriber.device)
                except RuntimeError:
                    if transcriber.device!='cuda':raise
                    context['estimated_turns']=segment(x,device='cpu')
                context['delivery_measurements']=measure(x,context['estimated_turns']['turns'],report['acoustic_observations'][name]['speech_activity'])
            except (RuntimeError,ValueError) as exc:context['speaker_estimation_error']=str(exc)
            report['conversation_context'][name]=context
            print(name+' local conversation context analyzed',flush=True);save()
        from audio_lab.emotion_features import annotate
        try:
            report['affect_model']=annotate(clips,report['conversation_context'],device='cpu')
        except (OSError,RuntimeError,ValueError) as exc:
            report['affect_model']={'state':'unavailable','reason':str(exc)}
        save()
    report['state']='complete';save()


if __name__=='__main__':main()
