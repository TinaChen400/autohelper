"""Offline 7B speech-reward candidate; never an automatic submission gate."""
import hashlib,json,time
from pathlib import Path
from audio_lab.dialogue_reward import DialogueScorer,reward_type,ROOT


class DialogueCandidateScorer(DialogueScorer):
    def _score(self,messages,audios):
        # The released reward processor prepends a task-specific system
        # message. The generic Omni processor does not; omit it and the
        # reward is evaluated outside its documented input format.
        prompt=json.loads((ROOT/'models/sdia-reward-7b/reward_prompt.json').read_text(encoding='utf-8'))
        messages=[{'role':'system','content':[{'type':'text','text':prompt['text']}]}]+messages
        return super()._score(messages,audios)

    def __init__(self,precision='nf4'):
        import torch,bitsandbytes as bnb
        from transformers import Qwen2_5OmniProcessor,Qwen2_5OmniThinkerConfig,BitsAndBytesConfig
        from transformers.utils.logging import disable_progress_bar
        disable_progress_bar();self.torch=torch;torch.set_num_threads(4)
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        path=ROOT/'models/sdia-reward-7b';base=ROOT/'models/conversation-omni-7b'
        self.processor=Qwen2_5OmniProcessor.from_pretrained(base,local_files_only=True,trust_remote_code=False)
        config=Qwen2_5OmniThinkerConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        options={'device_map':'auto','max_memory':{0:'9GiB','cpu':'18GiB'}} if precision=='bf16' else {
            'device_map':{'':0},'quantization_config':BitsAndBytesConfig(load_in_4bit=True,
                bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=['audio_tower','visual','lm_head','score_head'])}
        self.model,loading=reward_type().from_pretrained(path,config=config,local_files_only=True,
            trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True,**options)
        if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys')):
            raise RuntimeError('Candidate weights did not load exactly: '+str(loading))
        quantized=(bnb.nn.Linear4bit,bnb.nn.Linear8bitLt)
        if any(isinstance(m,quantized) for m in self.model.audio_tower.modules()) or isinstance(self.model.score_head,quantized):
            raise RuntimeError('Audio path and reward head must remain in original precision')
        # Reward inference uses hidden states, not vocabulary logits. This
        # avoids a large unused token projection, matching the official head.
        self.model.lm_head=torch.nn.Identity()
        self.model.eval()
        self.runtime={'source':json.loads((path/'source.json').read_text(encoding='utf-8')),
            'official_reward_prompt':json.loads((path/'reward_prompt.json').read_text(encoding='utf-8')),
            'precision':precision,'audio_encoder_quantized':False,'reward_head_quantized':False,
            'unused_lm_projection_bypassed':True,'pooling':'masked_mean','qualified':False,
            'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
