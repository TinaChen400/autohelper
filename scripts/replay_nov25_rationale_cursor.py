"""Real OCR on saved frames only; never connect to the desktop."""
import hashlib,json,sys
from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vision import Detector
from conversation_rationale import preinput_text_frame,field_text,unchanged_field_text


def main():
    source=ROOT/'tests/fixtures/nov25_rationale_cursor'
    target=ROOT/'artifacts/nov25_rationale_cursor_replay'
    target.mkdir(exist_ok=True)
    data=json.loads((source/'rationale_preinput_check.json').read_text(encoding='utf-8'))
    before=cv2.imread(str(source/'rationale_preinput_reference.png'))
    after=cv2.imread(str(source/'rationale_preinput_repaint.png'))
    detector=Detector()
    raw=field_text(detector,after,data['field'])
    clean=preinput_text_frame(before,after,data['field'],placeholder=True)
    observed=field_text(detector,clean,data['field'])
    assert unchanged_field_text(data['expected'],observed),observed
    report={'passed':True,'scope':'offline production field preprocessing and real OCR on incident frames',
        'raw_readback':raw,'corrected_readback':observed,'expected':data['expected'],
        'desktop_input_sent':False,'online_verified':False,'fresh_model_inference':False,
        'audio_model_or_scoring_changed':False,
        'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ('conversation_rationale.py','tests/test_conversation_rationale.py','scripts/replay_nov25_rationale_cursor.py')},
        'incident_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}}
    (target/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='incident_sha256'},ensure_ascii=True,indent=2))


if __name__=='__main__':main()
