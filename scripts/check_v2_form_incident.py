"""Replay the actual hidden-footer incident with CUDA OCR, without desktop input."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_GPU_OCR']='1'
if __name__=='__main__':
    import cv2
    from vision import Detector
    from v2_form_navigation import should_scroll_down
    path=ROOT/'tests/fixtures/dec04_v2_form_direction/rating_visible_footer_hidden.png'
    lines=Detector().rating_lines(cv2.imread(str(path)))
    down=should_scroll_down(lines,default=False)
    passed=down and any('Overall Preference' in t for _,t,s in lines if s>=.6)
    report={'passed':passed,'direction':'down' if down else 'up','input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256((ROOT/'v2_form_navigation.py').read_bytes()).hexdigest(),'real_gpu_ocr':True,'desktop_input':False,'text':[t for _,t,s in lines]}
    (ROOT/'artifacts/v2_form_incident_replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':passed,'direction':report['direction']}));raise SystemExit(0 if passed else 1)
