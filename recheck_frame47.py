import json
from pathlib import Path

def main():
 import cv2
 from vision import Detector
 from conversation_auto import player_rows
 from conversation_ocr import refine_timer_lines
 root=Path(__file__).resolve().parent
 d=json.loads((root/'artifacts/internal_media_validation_20261029_222059/frame47_diagnostic.json').read_text())
 image=cv2.imread(str(root/'artifacts/conversation_video_audio/frames/frame_0047.59.jpg'))
 lines=refine_timer_lines(Detector(),image,[(r['box'],r['text'],r['score']) for r in d['lines']])
 print(json.dumps(player_rows(lines,image)),flush=True)
if __name__=='__main__':main()
