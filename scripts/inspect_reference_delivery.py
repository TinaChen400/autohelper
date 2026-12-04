"""Read-only saved screenshot diagnostics, no desktop input."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

def main():
    from vision import Detector
    from reference_delivery import rationale_heading
    image=cv2.imread('tests/fixtures/dec02_reference_delivery/form.png')
    detector=Detector()
    lines=detector.ui_lines(image,max_aspect=120)
    for q,t,s in lines:
        if rationale_heading(t):print('heading',q,t,s,flush=True)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    for low,high in ((25,80),(8,24),(3,12)):
        contours,_=cv2.findContours(cv2.Canny(gray,low,high),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        print('candidates',low,[cv2.boundingRect(c) for c in contours if cv2.boundingRect(c)[2]>1000],flush=True)
    for level in (248,252):
        mask=(gray<level).astype(np.uint8)*255
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        print('faint',level,[cv2.boundingRect(c) for c in contours if cv2.boundingRect(c)[2]>1000],flush=True)

if __name__=='__main__':main()
