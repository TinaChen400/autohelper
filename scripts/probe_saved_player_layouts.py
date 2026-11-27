import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    import cv2
    from vision import Detector
    from conversation_auto import player_rows
    from conversation_ocr import refine_timer_lines
    detector=Detector();rows=[]
    for name in ('nov11_conversation_identity.png','nov11_conversation_players.png','nov4_conversation_before.png','scaled_player.png'):
        im=cv2.imread(str(ROOT/'tests/fixtures'/name));lines=detector.ui_lines(im,max_aspect=24)
        lines=refine_timer_lines(detector,im,lines);players=player_rows(lines,im)
        rows.append({'fixture':name,'shape':im.shape,'players':players})
        print(rows[-1],flush=True)
    (ROOT/'artifacts/player_layout_probe.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
