import time,json
from pathlib import Path

def main():
 import cv2
 from vision import Detector
 detector=Detector();detector.ocr.timeout=60
 for name in ('timer_resampling_retry.png','locked_zero_timer.png'):
  image=cv2.imread('tests/fixtures/'+name);started=time.monotonic()
  targets,issues,seconds=detector.detect(image)
  print(json.dumps({'fixture':name,'elapsed':time.monotonic()-started,'targets':list(targets),'issues':issues,'pid':detector.ocr.process.pid}),flush=True)
if __name__=='__main__':main()
