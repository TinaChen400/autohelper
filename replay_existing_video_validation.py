import json,time
from pathlib import Path

def main():
 import cv2
 from vision import Detector
 from conversation_auto import player_rows,start_listening_button
 from conversation_ocr import refine_timer_lines
 root=Path(__file__).resolve().parent
 frames=json.loads((root/'artifacts/conversation_video_audio/frames.json').read_text())
 output=root/'artifacts/internal_media_validation_20261029_222059/video_replay'
 output.mkdir(exist_ok=True);detector=Detector();results=[]
 # Uniform coverage plus final frame; original media stays untouched.
 selected=list(range(0,len(frames),max(1,len(frames)//14)))
 if len(frames)-1 not in selected:selected.append(len(frames)-1)
 for index in selected:
  row=frames[index];path=Path(row['path']);image=cv2.imread(str(root/path))
  if image is None:raise RuntimeError('Missing original video frame: '+str(path))
  started=time.monotonic();lines=detector.ui_lines(image,max_aspect=24);lines=refine_timer_lines(detector,image,lines);players=player_rows(lines,image)
  gate=None;gate_error=None
  try:gate=start_listening_button(lines,players)
  except RuntimeError as exc:gate_error=str(exc)
  results.append({'time':row['time'],'frame':str(path),'players':players,'start_button':gate,'gate_error':gate_error,
                  'ocr_seconds':time.monotonic()-started,'physical_input':False})
  (output/'scan_after.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
  print(json.dumps({'time':row['time'],'players':{k:v['control'] for k,v in players.items()},'gate':bool(gate)}),flush=True)
 print('frames='+str(len(results)),flush=True)
if __name__=='__main__':main()

