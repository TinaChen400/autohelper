"""Time recognition on original saved screenshots, without any desktop input."""
import json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.validate_six_conversation_variants import CASES
import cv2
from vision import Detector
from conversation_form import checked_screen

detector=Detector();rows=[]
for name,source,_ in CASES:
    folder=ROOT/'artifacts/conversation_auto'/source
    image_path=next((folder/n for n in ('rating_form_cache.png','before_fill.png') if (folder/n).exists()),None)
    if image_path is None:
        rows.append({'case':name,'state':'no_complete_original_form_screenshot'});continue
    image=cv2.imread(str(image_path));began=time.monotonic()
    if image.shape[:2] in ((870,1400),(700,1400)):
        rows.append({'case':name,'state':'excluded_known_local_replay_canvas','source':str(image_path)})
        continue
    try:
        screen=checked_screen(detector,image,keys=('speaker',) if name.startswith('reference') else ('responsiveness','naturalness','overall','human_a','human_b'))
        row={'case':name,'state':'recognized','keys':[r['key'] for r in screen['rows']],
             'seconds':time.monotonic()-began,'source':str(image_path)}
    except Exception as exc:
        row={'case':name,'state':'not_confirmed','seconds':time.monotonic()-began,'error':str(exc),'source':str(image_path)}
    rows.append(row);print(json.dumps(row,ensure_ascii=True),flush=True)
    (ROOT/'artifacts/six_variant_gpu_validation/original_screenshot_recognition.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
