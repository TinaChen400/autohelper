"""Saved original form pixels -> real CUDA OCR -> persistent subtype binding."""
import os,sys,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_GPU_OCR']='1'

def main():
    import cv2
    from types import SimpleNamespace
    from vision import Detector
    from v2_form_reader import attach
    from v2_form_binding import read
    from v2_subtypes import bind
    cases=[]
    for name in ('20261206_112156_131022','20261206_104056_466427','20261206_101132_312022'):
        source=ROOT/'artifacts/conversation_auto'/name
        target=ROOT/'artifacts/dec06_subtype_pixel_replay'/name;target.mkdir(parents=True,exist_ok=True)
        identity=json.loads((source/'identity.json').read_text(encoding='utf-8'))
        path=source/'v2_actual_form.png';image=cv2.imread(str(path));assert image is not None
        began=time.monotonic();detector=Detector();attach(detector)
        try:
            screen=read(detector,image,recognized_type=True)
            flow=SimpleNamespace(identity=identity,folder=target,log=lambda *a,**kw:None)
            bind(flow,screen);row=flow.v2_task_subtype
            assert row['number']==1 and row['id']=='overall_preference_rationale'
            assert row['identity']==dict(identity) and row['actual_form_verified']
            cases.append({'identity':dict(identity),'subtype_number':row['number'],'seconds':time.monotonic()-began,
                'image':str(path),'image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'binding':str(target/'v2_task_subtype.json'),'desktop_input_sent':False})
        finally:detector.ocr.close()
    report={'passed':True,'scope':'real saved-form CUDA OCR and subtype binding, not current online recognition','cases':cases}
    (ROOT/'artifacts/dec06_subtype_pixel_replay_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
