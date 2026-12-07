"""Bounded empty-output handling, preserving raw attempts and real audio input."""
import time
import json,hashlib
from audio_lab.durable_io import write_json

class AudioObservationUnavailable(RuntimeError):pass

def validate_empty_retry(folder,joint):
    from v2_joint_audio_notes import parse
    attempts=[]
    for number in (1,2):
        path=folder/f'joint_audio_raw_attempt_{number}.json'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=joint['generation_attempts_sha256'][str(number)]:
            raise ValueError('音频空输出补试证据哈希不一致')
        row=json.loads(path.read_text(encoding='utf-8'))
        if row['attempt']!=number:raise ValueError('音频补试次序不一致')
        attempts.append(row)
    if (attempts[0]['text'].strip() or attempts[1].get('retry_reason')!='empty_output'
            or parse(attempts[1]['text'])!=joint['observations']):
        raise ValueError('仅允许第一次为空、第二次完整有效的同序音频补试')

def generate(reviewer,inputs,tokens,folder,parse):
    attempts=[]
    for number in (1,2):
        began=time.monotonic()
        options={'max_new_tokens':320,'do_sample':False}
        if number==2:options['min_new_tokens']=24
        with reviewer.torch.inference_mode():outputs=reviewer.model.generate(**inputs,**options)
        generated=outputs[0][tokens:]
        raw=reviewer.processor.decode(generated,skip_special_tokens=True)
        attempt={'attempt':number,'text':raw,'generated_tokens':len(generated),
                 'generated_token_ids':generated.tolist() if hasattr(generated,'tolist') else list(generated),
                 'seconds':time.monotonic()-began,'retry_reason':'empty_output' if number==2 else None}
        attempts.append(attempt)
        write_json(folder/f'joint_audio_raw_attempt_{number}.json',attempt)
        write_json(folder/'joint_audio_raw.json',{'text':raw,'attempts':attempts})
        if not raw.strip():
            if number==1:continue
            raise AudioObservationUnavailable('音频模型连续两次返回空内容；本题录音已保留，未生成选择。')
        try:return parse(raw),len(attempts)
        except (ValueError,TypeError,KeyError) as exc:
            raise AudioObservationUnavailable('音频模型输出格式或A/B听感字段未通过核验；本题录音已保留，未生成选择。') from exc
    raise AssertionError('unreachable')
