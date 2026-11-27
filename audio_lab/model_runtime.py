"""Enable only a separately validated GPU naturalness runtime."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def fingerprint(root=ROOT):
    root=Path(root)
    files=[root/'naturalness_trial.py',root/'model_runtime.py',root/'pipeline.py',root/'torch_asr.py',
        root/'.venv_gpu/Scripts/python.exe',root/'.venv_gpu/Lib/site-packages/cpu_dependencies.pth',
        root/'.venv_gpu/Lib/site-packages/torch/version.py',
        root/'.venv_gpu/Lib/site-packages/torchvision/version.py',
        root/'.venv_gpu/Lib/site-packages/torchaudio/version.py']
    return hashlib.sha256(b''.join(path.read_bytes() for path in files)).hexdigest()


def executable(stage,fallback=False,root=ROOT):
    root=Path(root);cpu=root/'.venv/Scripts/python.exe'
    if stage not in ('naturalness','asr') or fallback:return str(cpu)
    try:
        ready=json.loads((root.parent/'artifacts/gpu_environment_validation.json').read_text(encoding='utf-8'))
        stages=ready.get('stages',[ready.get('stage')])
        if ready.get('enabled') is True and stage in stages and ready.get('fingerprint')==fingerprint(root):
            return str(root/'.venv_gpu/Scripts/python.exe')
    except (OSError,ValueError,TypeError):pass
    return str(cpu)
