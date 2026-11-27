"""Read prerecorded player evidence only; never connects to a desktop window."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    import cv2
    from vision import Detector
    from conversation_auto import player_rows
    rows=json.loads(Path('artifacts/conversation_video_audio/frames.json').read_text())
    detector=Detector(); result=[]
    for row in rows[::8]:
        image=cv2.imread(row['path'])
        lines,_=detector.ocr(image,use_cls=False)
        item={'time':row['time'],'players':player_rows(lines),
              'timers':[text for _,text,score in lines if score>.8 and '/' in text and ':' in text]}
        result.append(item)
        print(json.dumps(item),flush=True)
        Path('artifacts/conversation_video_audio/playback_scan.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
