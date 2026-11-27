"""Verify audio tokens, real encoder calls, and transcription without prompt leaks."""
import json
import argparse
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audio_lab.conversation_judge import audio_input
from audio_lab.conversation_review import AudioReviewer

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--precision',choices=['fp16','bf16'],default='fp16')
    parser.add_argument('--human-first',action='store_true');parser.add_argument('--no-cache',action='store_true');args=parser.parse_args()
    output=ROOT/('artifacts/audio_path_audit'+('_bf16' if args.precision=='bf16' else '')+('_human_first' if args.human_first else '')+('_no_cache' if args.no_cache else '')+os.environ.get('AUTOHELPER_AUDIT_SUFFIX',''));output.mkdir(exist_ok=True)
    engine=AudioReviewer(output,precision=args.precision);processor=engine.processor;model=engine.model;torch=engine.torch
    manifest=json.loads((ROOT/'artifacts/source_calibration/manifest.json').read_text(encoding='utf-8'))
    human=next(row for row in manifest['clips'] if row['label']=='human' and row['split']=='heldout')
    cases=[('original_A',audio_input(ROOT/'artifacts/conversation_offline_full/A.wav'),None),
           ('known_human',audio_input(human['path']),human['text']),
           ('noise',np.random.default_rng(42).normal(0,.1,16000*8).astype(np.float32),None)]
    if args.human_first:cases=[cases[1],cases[0],cases[2]]
    results=[]
    for name,audio,expected in cases:
        messages=[{'role':'system','content':[{'type':'text','text':'You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.'}]},
                  {'role':'user','content':[{'type':'audio','audio':'local.wav'},
                    {'type':'text','text':'Transcribe only the words actually spoken in this audio. If there is no speech, say NO SPEECH. Do not invent words.'}]}]
        text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=processor(text=text,audio=[audio],audio_kwargs={'sampling_rate':16000,'truncation':False},
                         return_tensors='pt',padding=True).to('cuda')
        calls=[]
        hook=model.audio_tower.register_forward_hook(lambda m,a,o:calls.append(True))
        try:
            with torch.inference_mode():
                generated=model.generate(**inputs,max_new_tokens=150,do_sample=False,use_cache=not args.no_cache,
                    eos_token_id=processor.tokenizer.eos_token_id,pad_token_id=processor.tokenizer.pad_token_id)
        finally:hook.remove()
        transcript=processor.batch_decode(generated[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0]
        result={'case':name,'audio_seconds':len(audio)/16000,'audio_encoder_calls':len(calls),
                'placeholder_tokens':int((inputs['input_ids']==getattr(model.config,'audio_token_id',getattr(model.config,'audio_token_index',-1))).sum()),
                'feature_lengths':inputs['feature_attention_mask'].sum(-1).cpu().tolist(),
                'output':transcript,'expected_text_not_in_prompt':expected}
        results.append(result)
        print(json.dumps(result,ensure_ascii=True),flush=True)
        (output/'audit.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
