"""Compare OCR thread counts on saved pixels only; no live input."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
def main():
    import cv2,os,ctypes
    from isolated_ocr import IsolatedOCR
    image=cv2.imread(str(ROOT/'tests/fixtures/dec02_dual_startup_timeout/page.png'))
    rows=[]
    for threads in (1,4):
        engine=IsolatedOCR(timeout=60,recognition_threads=threads)
        began=time.monotonic()
        try:
            lines=engine.ui_lines(image,max_aspect=18)
            row={'threads':threads,'seconds':time.monotonic()-began,'lines':len(lines),'passed':True}
        except Exception as exc:row={'threads':threads,'seconds':time.monotonic()-began,'error':str(exc),'passed':False}
        finally:engine.close()
        rows.append(row);print(json.dumps(row,ensure_ascii=True),flush=True)
    (ROOT/'artifacts/dec02_ocr_threads_benchmark.json').write_text(json.dumps(rows),encoding='utf-8')
if __name__=='__main__':main()
