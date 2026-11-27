import json
from pathlib import Path

def main():
 import cv2
 from vision import Detector
 from conversation_auto import player_rows
 path=Path('artifacts/conversation_video_audio/frames/frame_0047.59.jpg')
 image=cv2.imread(str(path));lines=Detector().ui_lines(image,max_aspect=24)
 output={'lines':[{'text':t,'score':float(s),'box':q.tolist()} for q,t,s in lines], 'players':player_rows(lines)}
 Path('artifacts/internal_media_validation_20261029_222059/frame47_diagnostic.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
 print(json.dumps([r for r in output['lines'] if any(k in r['text'].lower() for k in ('resume','pause','conversation','0:'))]))
if __name__=='__main__':main()
