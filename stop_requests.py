"""Per-run durable stop intents: one global status file cannot lose them."""
import hashlib
import json
import os
from pathlib import Path
import time
from audio_lab.durable_io import write_json


def queue_stop(root,run_id,hwnd,reason):
    folder=Path(root)/'artifacts/stop_requests';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(hashlib.sha256(run_id.encode()).hexdigest()+'.json')
    if not path.exists():
        write_json(path,{'id':run_id,'run_id':run_id,'hwnd':hwnd,'reason':reason,'queued_epoch':time.time()})
    return path


def pending(root):
    for path in sorted((Path(root)/'artifacts/stop_requests').glob('*.json')):
        try:request=json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        if request.get('run_id') and not request.get('resolved'):yield path,request


class StopRequestQueue:
    """Poll directory metadata each tick; reread only changed request files."""
    def __init__(self, root, *, clock=time.monotonic):
        self.folder = Path(root)/'artifacts/stop_requests'
        self.cached = {}
        self.clock = clock
        self.stamp = None
        self.reconcile_at = 0.

    def pending(self):
        try:
            stamp = self.folder.stat().st_mtime_ns
            now = self.clock()
            if (stamp == self.stamp and now < self.reconcile_at
                    and not any(item.get('run_id') and not item.get('resolved')
                                for _, item in self.cached.values())):
                return
            with os.scandir(self.folder) as entries:
                files = sorted((entry for entry in entries if entry.name.endswith('.json')),
                               key=lambda entry: entry.name)
        except FileNotFoundError:
            self.cached.clear()
            self.stamp = None
            return
        present = set()
        retry = False
        for entry in files:
            path = Path(entry.path)
            present.add(path)
            try:
                stat = entry.stat()
                fingerprint = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino)
                previous = self.cached.get(path)
                if previous is None or previous[0] != fingerprint:
                    request = json.loads(path.read_text(encoding='utf-8'))
                    if not isinstance(request, dict):
                        self.cached.pop(path, None)
                        retry = True
                        continue
                    self.cached[path] = (fingerprint, request)
                else:
                    request = previous[1]
            except (OSError, ValueError):
                # Retry unreadable/partial files next tick; never use stale state.
                self.cached.pop(path, None)
                retry = True
                continue
            if request.get('run_id') and not request.get('resolved'):
                yield path, dict(request)
        for removed in self.cached.keys() - present:
            self.cached.pop(removed, None)
        # Our writers publish atomically, changing the directory timestamp.
        # Also reconcile once per second for external in-place changes.
        self.stamp = None if retry else stamp
        self.reconcile_at = now + 1.


def resolve(path,result):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    write_json(path,{**data,'resolved':True,'result':result,'resolved_epoch':time.time()})
