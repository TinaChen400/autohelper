"""Verify the fresh OCR fallback against saved same-question frames only."""
import argparse,json
from pathlib import Path
import cv2


def main():
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args()
    from vision import Detector
    from conversation_rationale import locate
    from conversation_form_tracking import after_verified_input_ocr
    from conversation_form import checked_screen
    detector=Detector();p=args.folder
    before=cv2.imread(str(p/'rating_form_cache.png'));after=cv2.imread(str(p/'rationale_state_failure.png'))
    if before is None or after is None:raise ValueError('Saved input frames are required')
    screen=json.loads((p/'rating_form_cache.json').read_text(encoding='utf-8'))
    field=locate(detector.rating_lines(before),before,detector)
    try:
        fresh=checked_screen(detector,after);schema_error=None
    except RuntimeError as exc:fresh={};schema_error=str(exc)
    result=after_verified_input_ocr(detector,before,screen,after,field)
    report={'passed':result is not None,'live_input_sent':False,'field':field,
            'required_keys':[r['key'] for r in screen['rows']],
            'schema_error':schema_error,
            'fresh_controls':[{k:r.get(k) for k in ('key','label_box','options','selected','selection_state')} for r in fresh.get('rows',[])],
            'fresh_rows':[{k:r.get(k) for k in ('key','selected','selection_state')} for r in (result or {}).get('rows',[])]}
    (p/'rationale_reflow_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
