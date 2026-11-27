"""Offline saved-audio inference and evidence audit. Never imports live input."""
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=ROOT/'artifacts/conversation_auto/20261104_092313_944844')
    args=parser.parse_args()
    source=args.source if args.source.is_absolute() else ROOT/args.source
    folder=ROOT/'artifacts'/('offline_conversation_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    folder.mkdir()
    names=('A.wav','B.wav','identity.json','A_playback.json','B_playback.json')
    hashes={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in names}
    for name in names:shutil.copy2(source/name,folder/name)
    manifest={'source':str(source),'source_sha256_before':hashes,'output':str(folder),
        'real_ui_operated':False,'live_audio_recorded':False,'submitted':False,
        'purpose':'fresh local inference on original saved complete recordings'}
    (folder/'offline_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('offline_output='+str(folder),flush=True)
    from audio_lab.local_service import ensure_service
    ensure_service(ROOT)
    started=time.monotonic()
    with (folder/'offline_inference.log').open('w',encoding='utf-8') as log:
        process=subprocess.run([str(ROOT/'audio_lab/.venv_gpu/Scripts/python.exe'),'-X','utf8',
            str(ROOT/'audio_lab/conversation_pipeline.py'),str(folder)],stdout=log,stderr=subprocess.STDOUT,
            timeout=360,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    after={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in names}
    manifest.update(seconds=time.monotonic()-started,returncode=process.returncode,
                    source_sha256_after=after,source_files_unchanged=after==hashes)
    if process.returncode==0:
        result=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
        manifest.update(state=result['state'],judgments={k:v['judgment'] for k,v in result['judgments'].items()},
                        timing=json.loads((folder/'pipeline_timing.json').read_text(encoding='utf-8')))
    (folder/'offline_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'artifacts/offline_conversation_latest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)
    if process.returncode or after!=hashes:raise SystemExit(1)


if __name__=='__main__':main()
