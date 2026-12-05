"""Owned v2 worker; never changes the baseline audio entry point."""
import os,sys
os.environ['AUTOHELPER_WORKFLOW_V2']='1'

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('--cached',action='store_true');args=p.parse_args()
    from model_process import configure_headless_model_errors
    configure_headless_model_errors()
    from v2_single_comparison import install,uninstall
    from audio_lab.audio_device_lock import reserve_audio_gpu
    install()
    try:
        with reserve_audio_gpu():
            if args.cached:
                import json
                from pathlib import Path
                from v2_single_comparison import finalize
                finalize(args.folder,json.loads((Path(args.folder)/'conversation_review.json').read_text(encoding='utf-8')))
            else:
                from audio_lab.direct_delivery_notes import run
                run(args.folder)
    finally:uninstall()

if __name__=='__main__':main()
