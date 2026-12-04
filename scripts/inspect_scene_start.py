"""Read-only diagnostics against the retained short-scene screenshot."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    import cv2
    from vision import Detector,player_buttons,associate
    from rating_reader import question_marker
    from reference_delivery import task_profile
    detector=Detector();detector.player_layouts=[]
    image=cv2.imread('tests/fixtures/dec02_scene_speed/initial.png')
    lines=detector.ui_lines(image,max_aspect=18)
    print('lines',[(t,round(float(s),2)) for q,t,s in lines],flush=True)
    buttons=player_buttons(image,threshold=170)
    print('profile',task_profile(lines),'marker',question_marker(lines),'buttons',buttons,flush=True)
    import time
    for method in ('marker_consensus','partial_marker_consensus','compact_marker_consensus'):
        started=time.monotonic();result=getattr(detector,method)(image,lines)
        print(method,question_marker(result or []),time.monotonic()-started,flush=True)


if __name__=='__main__':main()
