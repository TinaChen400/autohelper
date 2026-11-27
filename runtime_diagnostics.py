"""Keep native and callback tracebacks on disk, including hard interpreter crashes."""
import faulthandler
import os
from pathlib import Path
import sys
import traceback

_stream = None


def install(role='assistant'):
    global _stream
    if _stream is not None:return
    folder=Path(__file__).resolve().parent/'artifacts'
    folder.mkdir(exist_ok=True)
    _stream=(folder/f'{role}_native_{os.getpid()}.log').open('a',encoding='utf-8',buffering=1)
    faulthandler.enable(file=_stream,all_threads=True)
    def report(kind,value,tb):
        traceback.print_exception(kind,value,tb,file=_stream)
        _stream.flush()
    sys.excepthook=report
    return report
