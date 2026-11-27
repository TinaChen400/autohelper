import time,json
from pathlib import Path

def main():
 import cv2
 from rapidocr_onnxruntime import RapidOCR
 from screen_ocr import ui_text_lines
 root=Path(__file__).resolve().parent
 engine=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,rec_batch_num=1,rec_model_path=str(root/'audio_lab/models/english-ocr/en_PP-OCRv4_rec_mobile.onnx'))
 image=cv2.imread(str(root/'tests/fixtures/timer_resampling_retry.png'))
 scale=min(1,1280/image.shape[1],900/image.shape[0]);image=cv2.resize(image,None,fx=scale,fy=scale)
 results=[]
 for aspect in (12,24):
  batch=1
  engine.text_rec.rec_batch_num=batch;engine.ui_crop_cache={}
  started=time.monotonic();lines=ui_text_lines(engine,image,max_aspect=aspect)
  row={'batch':batch,'aspect':aspect,'seconds':time.monotonic()-started,'count':len(lines),'texts':[t for q,t,s in lines]}
  results.append(row);print(json.dumps({k:v for k,v in row.items() if k!='texts'}),flush=True)
 (root/'artifacts/quality_integration_20261030_093005/ocr_aspect_benchmark.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
if __name__=='__main__':main()

