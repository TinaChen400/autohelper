"""Local mean-pooled SDiaReward inference using reviewed Apache-2.0 design.

Reference: https://github.com/MM-Speech/SDiaReward
No downloaded Python or training-argument pickle is executed.
The scalar is a joint dialogue reward, not three independent quality labels.
"""
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parent


def reward_type():
    import torch
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration

    class DialogueReward(Qwen2_5OmniThinkerForConditionalGeneration):
        def __init__(self,config):
            super().__init__(config)
            self.score_head=torch.nn.Linear(config.text_config.hidden_size,1,bias=False)
            self.post_init()

        def score(self,**inputs):
            self.rope_deltas=None
            output=super().forward(**inputs,use_cache=False,output_hidden_states=True,return_dict=True)
            hidden=output.hidden_states[-1]
            weights=inputs['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            pooled=(hidden*weights).sum(dim=1)/weights.sum(dim=1).clamp_min(1)
            return self.score_head(pooled).float().reshape(-1)

    return DialogueReward


class DialogueScorer:
    def __init__(self):
        import torch
        import transformers
        from transformers import Qwen2_5OmniProcessor,Qwen2_5OmniThinkerConfig
        self.torch=torch;torch.set_num_threads(4)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Validated CUDA/BF16 dialogue runtime unavailable')
        path=ROOT/'models/sdia-reward-3b'
        base=ROOT/'models/conversation-omni'
        self.processor=Qwen2_5OmniProcessor.from_pretrained(base,local_files_only=True,trust_remote_code=False)
        config=Qwen2_5OmniThinkerConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model,loading=reward_type().from_pretrained(path,config=config,local_files_only=True,
            trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
        if loading.get('missing_keys') or loading.get('unexpected_keys') or loading.get('mismatched_keys'):
            raise RuntimeError('Dialogue reward weights did not load exactly: '+str(loading))
        self.model=self.model.to('cuda').eval()
        self.runtime={'source':json.loads((path/'source.json').read_text(encoding='utf-8')),
            'processor_source':json.loads((base/'source.json').read_text(encoding='utf-8')),
            'compute_dtype':'bf16','quantized':False,'pooling':'masked_mean','transformers_version':transformers.__version__,
            'torch_version':torch.__version__,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'joint_dialogue_reward_not_independent_criterion_labels','remote_code_executed':False}

    def score_audio(self,audio):
        messages=[{'role':'user','content':[{'type':'audio','audio':'local.wav'}]}]
        return self._score(messages,[audio])

    def score_turns(self,audio,turns):
        first=turns[0]['speaker'];messages=[];clips=[];last=0
        for i,turn in enumerate(turns):
            start=round(turn['start']*16000);end=round(turn['end']*16000)
            if start!=last or end<=start:raise ValueError('Turn segmentation drops or duplicates audio')
            clips.append(audio[start:end]);last=end
            messages.append({'role':'user' if turn['speaker']==first else 'assistant',
                'content':[{'type':'audio','audio':'local-turn-'+str(i)}]})
        if last!=len(audio):raise ValueError('Turn segmentation does not cover the complete recording')
        return self._score(messages,clips)

    def _score(self,messages,audios):
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
        inputs=self.processor(text=text,audio=audios,audio_kwargs={'sampling_rate':16000,'truncation':False},
            return_tensors='pt',padding=True).to('cuda',dtype=self.torch.bfloat16)
        lengths=inputs['feature_attention_mask'].sum(-1).cpu().tolist()
        if len(lengths)!=len(audios) or any(abs(n-len(a)/160)>2 for n,a in zip(lengths,audios)):
            raise RuntimeError('Dialogue reward features truncate the recording')
        began=time.monotonic()
        with self.torch.inference_mode():value=float(self.model.score(**inputs).item())
        return {'reward':value,'audio_seconds':sum(len(a) for a in audios)/16000,'feature_lengths':lengths,
                'seconds':time.monotonic()-began}
