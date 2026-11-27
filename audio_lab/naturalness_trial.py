"""UTMOSv2 naturalness trial. Downloads official weights only when explicitly run."""
import argparse
import json
import os
from pathlib import Path
import time
import wave
import random
import numpy as np

ROOT=Path(__file__).resolve().parent
os.environ['HF_HOME']=str(ROOT/'models'/'utmos-hf')
os.environ['TORCH_HOME']=str(ROOT/'models'/'utmos-torch')


def choose_threads(count=None):
    count=os.cpu_count() if count is None else count
    return 8 if count and count>=16 else 4


def choose_device(torch,requested):
    if requested=='cpu':return 'cpu'
    try:
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=4*1024**3:return 'cuda'
    except (RuntimeError,AttributeError):pass
    if requested=='cuda':raise RuntimeError('CUDA unavailable or free memory below 4 GiB')
    return 'cpu'

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('folder',type=Path)
    parser.add_argument('--responses-only',action='store_true')
    parser.add_argument('--threads',type=int,choices=(2,4,8))
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    args=parser.parse_args()
    import torch
    import utmosv2
    from huggingface_hub import hf_hub_download
    threads=args.threads or choose_threads()
    torch.set_num_threads(threads)
    device=choose_device(torch,args.device)
    if device=='cuda':
        from utmosv2._core.model import _common
        _common.autocast=lambda:torch.autocast(device_type='cuda',enabled=False)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    t=time.perf_counter()
    checkpoint=hf_hub_download('sarulab-speech/UTMOSv2','fold0_s42_best_model.pth')
    model=utmosv2.create_model(pretrained=True,checkpoint_path=checkpoint,device='cpu')
    report={'model':'sarulab-speech/UTMOSv2','config':'fusion_stage3','fold':0,
            'device':device,'torch_version':torch.__version__,'cpu_threads':threads,'precision':'float32','repetitions':3,'seed':42,'load_and_download_seconds':time.perf_counter()-t,
            'scores':{},'ratings_applied':False,'note':'自然度MOS预测；不能定位重音错误，未按当前任务校准。'}
    for name in (('A','B') if args.responses_only else ('Input','A','B')):
        with wave.open(str(args.folder/f'{name}.wav')) as source:
            rate=source.getframerate()
            x=np.frombuffer(source.readframes(source.getnframes()),dtype='<i2').reshape(-1,source.getnchannels()).astype(np.float32).mean(axis=1)/32768
        t=time.perf_counter()
        # Reproducible crop/repetition sampling when comparing thread counts.
        # All three repetitions and the complete input remain unchanged.
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        result=model.predict(data=x,sr=rate,device=device,num_workers=0,num_repetitions=3,remove_silent_section=False,verbose=False)
        report['scores'][name]={'mos':float(np.asarray(result).reshape(-1)[0]),'seconds':time.perf_counter()-t}
        (args.folder/'naturalness.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))

if __name__=='__main__': main()
