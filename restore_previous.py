"""Restore the pre-repair source, preserving recordings, models and settings."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import zipfile
from single_instance import SingleInstance

ROOT=Path(__file__).resolve().parent

def main():
    lock=SingleInstance(ROOT)
    if not lock.acquire():
        raise RuntimeError('Close the assistant before restoring the previous version.')
    try:
        source=ROOT/'backups/before_evening_repair_20261020.zip'
        with zipfile.ZipFile(source) as archive:
            manifest=json.loads(archive.read('backup_manifest.json'))
            files={}
            for name,expected in manifest['files'].items():
                destination=(ROOT/name).resolve()
                destination.relative_to(ROOT.resolve())
                data=archive.read(name)
                if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Backup checksum mismatch: '+name)
                files[name]=(destination,data)
            saved=ROOT/'backups'/('before_rollback_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.zip')
            with zipfile.ZipFile(saved,'x',compression=zipfile.ZIP_DEFLATED) as current:
                for name,(destination,_) in files.items():
                    if destination.exists():current.write(destination,name)
            for name,(destination,data) in files.items():
                # Personal settings are retained. Rollback changes code and
                # fixtures only, never the user's runtime data/configuration.
                if destination.suffix.lower()=='.json' and not name.startswith('tests/'):continue
                destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes(data)
        (ROOT/'release_info.json').write_text(json.dumps({'version':'before-evening-repair-20261020','restored_from':str(source)},indent=2),encoding='utf-8')
        from fault_guard import restart_idle_guard
        restart_idle_guard(ROOT)
        print('Previous version restored. Recordings, models and settings preserved.')
        print('Open start_integrated.bat to use the restored assistant.')
    finally:lock.close()

if __name__=='__main__':main()
