"""Serialize independent local model processes on the shared audio GPU."""
from contextlib import contextmanager
from pathlib import Path
from filelock import FileLock

ROOT=Path(__file__).resolve().parents[1]

@contextmanager
def reserve_audio_gpu(path=None,timeout=180):
    path=Path(path) if path is not None else ROOT/'artifacts/audio_inference_gpu.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(path),timeout=timeout):yield
