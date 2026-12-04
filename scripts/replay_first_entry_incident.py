"""Replay a retained first-entry failure without opening or operating a page."""
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main(image_path,output):
    import cv2
    from vision import Detector
    from conversation_entry import read_entry_profile,entry_profile
    from rating_reader import question_marker
    image_path,output=Path(image_path),Path(output)
    output.mkdir(parents=True,exist_ok=False)
    image=cv2.imread(str(image_path))
    if image is None:raise ValueError('Saved image could not be decoded')
    detector=Detector();began=time.monotonic()
    profile=read_entry_profile(detector,image);seconds=time.monotonic()-began
    # Fault injection uses actual decoded body pixels, not invented rubric text.
    short=detector.last_entry_lines
    without_title=[r for r in short if not ('ttsmulti' in ''.join(c for c in r[1].lower() if c.isalpha()))]
    injected=entry_profile(detector,image,without_title)
    files=('conversation_entry.py','integrated_app.py','scripts/replay_first_entry_incident.py')
    report={'scope':'offline production entry read on retained stopped frame; first live entry pixels were not retained',
        'image':str(image_path),'image_sha256':hashlib.sha256(image_path.read_bytes()).hexdigest(),
        'identity':question_marker(short),'profile':profile,'entry_seconds':seconds,
        'title_removed_fault_injection_profile':injected,
        'passed':profile=='no_reference_listen_first' and injected==profile,
        'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in files},
        'audio_listening_verified':False,'desktop_input_sent':False,'submitted':False}
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True))
    return 0 if report['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('image');parser.add_argument('output')
    args=parser.parse_args();raise SystemExit(main(args.image,args.output))
