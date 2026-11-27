"""CPU audio observations followed by bound per-form evidence reasoning."""
import argparse
import json
from pathlib import Path
from audio_lab.durable_io import write_json


def inference_budget(durations):
    import math
    if not durations or any(not math.isfinite(v) or v<=0 for v in durations.values()):
        raise ValueError('Verified positive recording durations required')
    return min(1800,max(360,round(120+sum(durations.values())*2+
                                sum(math.ceil(v/8) for v in durations.values())*60)))


def run(folder):
    from audio_lab.direct_delivery_notes import run as notes
    result=notes(folder,device='cpu')
    result['question_identity']=json.loads((Path(folder)/'identity.json').read_text(encoding='utf-8'))
    write_json(Path(folder)/'conversation_review.json',result)
    write_json(Path(folder)/'pipeline_timing.json',{
        'total_seconds':result['elapsed_seconds'],'inference_device':'cpu',
        'excludes_web_playback_and_replay':True})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    try:
        from filelock import FileLock
        with FileLock(str(Path(__file__).resolve().parents[1]/'artifacts/cpu_audio_inference.lock'),timeout=180):
            print(json.dumps(run(args.folder),ensure_ascii=True),flush=True)
    except Exception as exc:
        write_json(args.folder/'pipeline_failure.json',{'error':str(exc),'type':type(exc).__name__})
        raise
