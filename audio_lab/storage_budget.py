"""Fail before capture when remaining disk space cannot cover its PCM budget."""
import shutil
from pathlib import Path


class StorageUnavailable(RuntimeError):
    pass


def require_space(folder,planned_seconds=600,reserve_bytes=256*1024**2):
    existing=Path(folder).resolve()
    while not existing.exists() and existing!=existing.parent:existing=existing.parent
    required=round(planned_seconds*48000*2*2)+reserve_bytes
    free=shutil.disk_usage(existing).free
    if free<required:
        raise StorageUnavailable(f'录音磁盘空间不足：剩余 {free//1024**2} MB，至少需要 {required//1024**2} MB；已停止写入，原录音保留。')
    return {'free_bytes':free,'required_bytes':required}
