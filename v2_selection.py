"""Neutral selected surfaces on the actual four-choice v2 form."""
import cv2,numpy as np
from v2_geometry import contour_bounds
from rating_reader import refresh_selections as original,button_region,judgment_name

def colored_outer_surface(image,text_box,evidence):
 """Selected A/B requires a real broad color component, not its outline."""
 tx,ty,tw,th=map(int,text_box)
 heights=[v['button_box'][3] for v in evidence.values() if v.get('state')=='clear' and v.get('button_box')]
 if len(heights)<2:return None
 expected=float(np.median(heights));pad=max(12,round(expected))
 left,top=max(0,tx-pad),max(0,ty-pad)
 crop=image[top:min(image.shape[0],ty+th+pad),left:min(image.shape[1],tx+tw+pad)]
 hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
 mask=((hsv[:,:,1]>70)&(hsv[:,:,2]>100)).astype(np.uint8)*255
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
 contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);found=[]
 for contour in contours:
  x,y,w,h=contour_bounds(contour);bx,by=x+left,y+top
  if (x<=0 or y<=0 or x+w>=crop.shape[1] or y+h>=crop.shape[0] or
      not .8*expected<=h<=1.2*expected or bx>tx+1 or by>ty+1 or bx+w<tx+tw-1 or by+h<ty+th-1):continue
  inside=hsv[y+3:y+h-3,x+3:x+w-3]
  fill=float(np.mean(inside[:,:,1]>70));white=float(np.mean((inside[:,:,1]<15)&(inside[:,:,2]>=243)))
  if fill>=.70 and white<.25:found.append({'state':'selected','button_box':(bx,by,w,h),
     'v2_actual_colored_component':True,'surface_fill_fraction':fill,'surface_white_fraction':white})
 return found[0] if len(found)==1 else None

def clear_outer_surface(image,text_box,evidence):
 """Recover an empty control only from its actual four-sided outer border."""
 tx,ty,tw,th=map(int,text_box)
 heights=[v['button_box'][3] for v in evidence.values() if v.get('state')=='clear' and v.get('button_box')]
 if len(heights)<2:return None
 expected=float(np.median(heights));pad=max(12,round(expected))
 left,top=max(0,tx-pad),max(0,ty-pad)
 right,bottom=min(image.shape[1],tx+tw+pad),min(image.shape[0],ty+th+pad)
 edges=cv2.Canny(image[top:bottom,left:right],8,30)
 edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
 contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
 candidates=[]
 for contour in contours:
  x,y,w,h=contour_bounds(contour)
  if x<=0 or y<=0 or x+w>=edges.shape[1] or y+h>=edges.shape[0]:continue
  bx,by=x+left,y+top
  if not (.8*expected<=h<=1.2*expected and h>=th*1.7 and
          bx<=tx-3 and by<=ty-3 and bx+w>=tx+tw+3 and by+h>=ty+th+3):continue
  rim=edges[y:y+h,x:x+w]>0
  support=[float(np.mean(np.any(rim[:3],axis=0))),float(np.mean(np.any(rim[-3:],axis=0))),
           float(np.mean(np.any(rim[:,:3],axis=1))),float(np.mean(np.any(rim[:,-3:],axis=1)))]
  if min(support)<.65:continue
  inset=max(3,round(h*.12));crop=image[by+inset:by+h-inset,bx+inset:bx+w-inset]
  hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
  white=float(np.mean((hsv[:,:,1]<15)&(hsv[:,:,2]>=243)))
  color=float(np.mean(hsv[:,:,1]>70));dark=float(np.mean(hsv[:,:,2]<145))
  if white>=.65 and color<.10 and dark<.15:
   candidates.append({'state':'clear','button_box':(bx,by,w,h),'v2_outer_border_verified':True,
      'rim_support':support,'surface_white_fraction':white,'surface_fill_fraction':color,'surface_dark_fraction':dark})
 return min(candidates,key=lambda c:c['button_box'][2]*c['button_box'][3]) if candidates else None

def refresh(image,rows):
 result=original(image,rows)
 for row in result:
  if row.get('key')!='overall' or {judgment_name(n) for n in row['options']}!={'A','B','Both Good','Both Bad'}:continue
  if row['selection_state']=='selected':continue
  evidence=row['selection_evidence'];selected=[]
  for name,text_box in row['options'].items():
   if evidence[name]['state']=='unknown':
    recovered=(colored_outer_surface(image,text_box,evidence) if judgment_name(name) in ('A','B') else None)
    recovered=recovered or clear_outer_surface(image,text_box,evidence)
    if recovered:evidence[name]=recovered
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
  all_selected=[name for name,item in evidence.items() if item['state']=='selected']
  unknown=any(item['state']=='unknown' for item in evidence.values())
  if len(all_selected)==1 and not unknown:row.update(selected=all_selected[0],selection_state='selected')
  elif not all_selected and not unknown:row.update(selected=None,selection_state='none')
 return result
