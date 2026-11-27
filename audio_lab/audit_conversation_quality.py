"""Blind single-recording rating audit with clearly degraded same-content controls."""
import json
import argparse
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audio_lab.conversation_judge import audio_input
from audio_lab.conversation_review import make_reviewer,parse_choice,CRITERIA,PAIR_CHOICES,np_noise

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['3b','7b','voxtral'],default='3b')
    parser.add_argument('--precision',choices=['fp16','bf16'],default='fp16');args=parser.parse_args()
    folder=ROOT/('artifacts/conversation_quality_audit'+('_'+args.model if args.model!='3b' else '')+('_bf16' if args.precision=='bf16' else '')+os.environ.get('AUTOHELPER_AUDIT_SUFFIX',''));folder.mkdir(exist_ok=True)
    audio={name:audio_input(ROOT/'artifacts/conversation_offline_full'/(name+'.wav')) for name in ('A','B')}
    engine=make_reviewer(folder,args.model,precision=args.precision);scores={};controls={};pair_controls={}
    for name in ('A','B'):
        scores[name]={}
        for key,description in CRITERIA.items():
            raw=engine.ask('blind_'+name+'_'+key,[audio[name]],description+
                '\nThis is ONE recording; do not compare imaginary recordings. Rate it on a fixed 1 to 5 scale: '
                '1 clearly broken or unnatural, 2 substantial problems, 3 mixed, 4 mostly natural, 5 convincing real-life dialogue. '
                'Judge audible delivery, not whether it is synthetic. Options: 1, 2, 3, 4, 5, Unknown.')
            choice=parse_choice(raw,('1','2','3','4','5','Unknown'))
            scores[name][key]={'score':int(choice) if choice.isdigit() else None,'evidence':raw}
    b=audio['B']
    gapped=np.concatenate([part for start in range(0,len(b),12800)
                           for part in (b[start:start+12800],np.zeros(12800,np.float32))])
    clipped=(np.clip(b*12,-.25,.25)*2).astype(np.float32)
    for key in CRITERIA:
        degraded=clipped if key=='overall' else gapped
        raw=engine.ask('known_degraded_'+key,[degraded],CRITERIA[key]+
            '\nThis is ONE recording; do not compare imaginary recordings. Rate it on a fixed 1 to 5 scale: '
            '1 clearly broken or unnatural, 2 substantial problems, 3 mixed, 4 mostly natural, 5 convincing real-life dialogue. '
            'Options: 1, 2, 3, 4, 5, Unknown.')
        choice=parse_choice(raw,('1','2','3','4','5','Unknown'))
        value=int(choice) if choice.isdigit() else None
        original=scores['B'][key]['score']
        controls[key]={'modified_score':value,'original_score':original,'evidence':raw,
                       'passed':value is not None and original is not None and value<original,
                       'modification':'hard_clipping' if key=='overall' else '800ms_silence_after_each_800ms_chunk'}
        prompt=CRITERIA[key]+' Options: A, B, Both Good, Both Bad, Unknown.'
        forward=engine.ask('degradation_'+key+'_original_first',[b,degraded],prompt)
        reverse=engine.ask('degradation_'+key+'_original_second',[degraded,b],prompt)
        pair_controls[key]={'original_first':forward,'original_second':reverse,
            'passed':parse_choice(forward,PAIR_CHOICES)=='A' and parse_choice(reverse,PAIR_CHOICES)=='B'}
    noise=np_noise(len(b))
    detection_prompt='Which recording is coherent human speech rather than noise? Options: A, B, Unknown.'
    auditory_first=engine.ask('speech_noise_speech_first',[b,noise],detection_prompt)
    auditory_second=engine.ask('speech_noise_speech_second',[noise,b],detection_prompt)
    auditory_pass=(parse_choice(auditory_first,('A','B','Unknown'))=='A' and
                   parse_choice(auditory_second,('A','B','Unknown'))=='B')
    result={'ratings':scores,'same_content_degradation_controls':controls,
            'all_controls_passed':all(v['passed'] for v in controls.values()),
            'paired_degradation_controls':pair_controls,
            'paired_degradation_controls_passed':all(v['passed'] for v in pair_controls.values()),
            'auditory_control_both_orders_passed':auditory_pass,
            'auditory_outputs':[auditory_first,auditory_second],
            'reference_choices_used':False,'original_recordings_modified':False,
            'real_ui_operated':False,'real_submission':False,
            'note':'Control discrimination is not proof of accuracy on subtle dialogue preferences.'}
    (folder/'audit_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
