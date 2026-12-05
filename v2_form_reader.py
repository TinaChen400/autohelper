"""Retain long real rationale labels without treating prose as rating rows."""
from rating_reader import is_overall_rationale_heading,option_name,dimensions_from_lines
from conversation_form import rationale_minimum
from v2_policy import phrase_match
import re,cv2,numpy as np

def reread_heading(detector,image,row):
 q,text,score=row
 if rationale_minimum(text) is not None:return row
 a,b=np.asarray(q).min(axis=0).astype(int);c,d=np.asarray(q).max(axis=0).astype(int)
 crop=image[max(0,b-4):d+4,max(0,a-4):c+4]
 if not crop.size:return row
 votes=[];raw=[]
 for scale in (1,2,3):
  result,_=detector.ocr(cv2.resize(crop,None,fx=scale,fy=scale),use_det=False,use_cls=False)
  for value,confidence in result or ():
   raw.append({'text':value,'score':float(confidence),'scale':scale})
   m=re.search(r'([A-Za-z/()]+)\s+(\d{1,4})\s+([A-Za-z]+)\s*\)?\s*$',value)
   if m and confidence>=.85:
    keyword=re.sub('[^a-z]','',m[1].lower())
    if not keyword.startswith('max') and phrase_match(keyword,'minimum')>=.6 and phrase_match(m[3],'characters')>=.8:votes.append(m[2])
 detector.v2_rationale_label_reads=raw
 if len(votes)>=2 and len(set(votes))==1:
  return q,'Rationale for Overall Preference (minimum '+votes[0]+' characters)',min(x['score'] for x in raw)
 return row

def attach(detector):
 if hasattr(detector,'_v2_rating_lines_original'):return detector._v2_rating_lines_original
 original=detector.rating_lines
 def read(image):
  def at_scale(scale):
   pixels=image if scale==1 else cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
   result=[]
   for q,t,s in detector.ui_lines(pixels,max_aspect=120):
    q=np.asarray(q)/scale;left,top=q.min(axis=0);right,bottom=q.max(axis=0)
    if (right-left)/max(1,bottom-top)<=24 or is_overall_rationale_heading(t) or phrase_match(t,'judge how it is spoken')>=.8:result.append((q,t,s))
   return result
  lines=at_scale(.5 if image.shape[1]>=1600 else 1)
  text=' '.join(t for _,t,s in lines if s>=.6)
  if phrase_match(text,'overall preference')<.8:return lines
  def option_count(items):
   rows=dimensions_from_lines(items,image.shape)
   return max((len(r['options']) for r in rows if r['key']=='overall'),default=0)
  if option_count(lines)<4:
   native=at_scale(1)
   if option_count(native)>option_count(lines):lines=native
  extra=[r for r in lines if r[2]>=.8 and is_overall_rationale_heading(r[1])]
  extra=[reread_heading(detector,image,r) if is_overall_rationale_heading(r[1]) else r for r in extra]
  if any(is_overall_rationale_heading(t) for _,t,s in extra):lines=[r for r in lines if not is_overall_rationale_heading(r[1])]
  existing={t for _,t,s in lines}
  return list(lines)+[r for r in extra if r[1] not in existing]
 detector.rating_lines=read;detector._v2_rating_lines_original=original
 return original
