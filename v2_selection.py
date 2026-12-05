"""Neutral selected surfaces on the actual four-choice v2 form."""
import cv2,numpy as np
from rating_reader import refresh_selections as original,button_region,judgment_name

def refresh(image,rows):
 result=original(image,rows)
 for row in result:
  if row.get('key')!='overall' or {judgment_name(n) for n in row['options']}!={'A','B','Both Good','Both Bad'}:continue
  if row['selection_state']=='selected':continue
  evidence=row['selection_evidence'];selected=[]
  for name,text_box in row['options'].items():
   if name not in ('Both Good','Both Bad') or evidence[name]['state']!='unknown':continue
   box=button_region(image,text_box)
   if box is None:continue
   x,y,w,h=box;inset=max(3,round(h*.1));crop=image[y+inset:y+h-inset,x+inset:x+w-inset]
   if not crop.size:continue
   hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
   gray=float(np.mean((hsv[:,:,1]<35)&(hsv[:,:,2]>=145)&(hsv[:,:,2]<243)))
   white=float(np.mean((hsv[:,:,1]<12)&(hsv[:,:,2]>=243)))
   median_v=float(np.median(hsv[:,:,2]));median_s=float(np.median(hsv[:,:,1]))
   other='Both Bad' if name=='Both Good' else 'Both Good'
   others_clear=all(v.get('state')=='clear' for n,v in evidence.items() if n!=name)
   if gray>=.65 and white<.2 and 145<=median_v<243 and median_s<35 and others_clear:
    selected.append(name)
    evidence[name]={**evidence[name],'state':'selected','v2_enclosed_neutral_surface':True,
      'gray_fraction':gray,'white_fraction':white,'median_v':median_v,'median_s':median_s,'button_box':box}
  if len(selected)==1:row.update(selected=selected[0],selection_state='selected')
 return result
