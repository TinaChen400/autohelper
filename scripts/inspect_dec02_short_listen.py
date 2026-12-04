"""Saved screenshot diagnostics; no desktop input."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    import cv2
    from vision import Detector
    from conversation_auto import player_rows
    from conversation_listening import timeline_box
    image=cv2.imread(str(ROOT/'tests/fixtures/dec02_waveform_short_listen/analysis_listening_interruption.png'))
    detector=Detector();lines=detector.ui_lines(image,max_aspect=120)
    players=player_rows(lines,image)
    result={'players':players,'bars':{k:timeline_box(image,v) for k,v in players.items()},
        'lines':[{'box':q.tolist(),'text':t,'score':float(s)} for q,t,s in lines]}
    (ROOT/'artifacts/dec02_waveform_players.json').write_text(json.dumps(result,ensure_ascii=True),encoding='utf-8')
    print(json.dumps({'players':players,'bars':result['bars']}))

if __name__=='__main__':main()
