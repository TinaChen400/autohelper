import json
from pathlib import Path

def main():
 import cv2
 from vision import Detector
 from conversation_form import checked_screen
 detector=Detector();results=[]
 for time in ('0066.13','0076.15'):
  image=cv2.imread('artifacts/conversation_video_audio/frames/frame_'+time+'.jpg')
  try:
   screen=checked_screen(detector,image)
   result={'frame':time,'state':'recognized','rows':[{k:r.get(k) for k in ('key','selected','selection_state')} for r in screen['rows']]}
  except Exception as exc:result={'frame':time,'state':'rejected','error':str(exc)}
  results.append(result);print(json.dumps(result),flush=True)
 Path('artifacts/internal_media_validation_20261029_222059/recorded_form_scan.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
if __name__=='__main__':main()
