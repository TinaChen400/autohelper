"""Interruptible previews of the captured clips; never seek/reset the webpage."""
from pathlib import Path
import time
import wave


def play(source,seconds,stop,wait,*,backend=None):
    if stop():return False
    if backend is None:
        import winsound
        backend=winsound
    source=Path(source)
    target=source.with_name(source.stem+'_short_listen.wav')
    with wave.open(str(source),'rb') as audio:
        params=audio.getparams()
        frames=audio.readframes(min(audio.getnframes(),round(seconds*audio.getframerate())))
    with wave.open(str(target),'wb') as audio:
        audio.setparams(params);audio.writeframes(frames)
    if stop():return False
    backend.PlaySound(str(target),backend.SND_FILENAME|backend.SND_ASYNC|backend.SND_NODEFAULT)
    deadline=time.monotonic()+seconds
    try:
        while not stop():
            remaining=deadline-time.monotonic()
            if remaining<=0:return True
            wait(min(.04,remaining))
        return False
    finally:backend.PlaySound(None,0)
