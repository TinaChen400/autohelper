"""Flush checkpoints before publishing metadata or reporting saved audio."""
import json
import os
from pathlib import Path
import tempfile
import time


def checkpoint(stream):
    stream.flush()
    os.fsync(stream.fileno())


def write_json(path, data):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as output:
            json.dump(data, output, ensure_ascii=False, indent=2)
            checkpoint(output)
        # Readers/antivirus can briefly hold Windows files without delete
        # sharing. Retry the atomic publish; never truncate the live JSON.
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt==5:raise
                time.sleep(min(.08,.01*2**attempt))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
