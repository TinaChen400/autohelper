"""Retain long real rationale labels without treating prose as rating rows."""
from rating_reader import is_overall_rationale_heading,option_name,dimensions_from_lines
from conversation_form import rationale_minimum
from v2_policy import phrase_match
import re,cv2,numpy as np
from v2_geometry import contour_bounds

def overall_label(text,score):
 """An I-beam may hide the first overall letter; preference stays literal."""
 from difflib import SequenceMatcher
 words=re.sub('[^a-z ]','',text.lower()).strip()
 match=re.fullmatch(r'([a-z]{5,9})\s+preference',words)
 if score>=.8 and match and SequenceMatcher(None,match[1],'overall').ratio()>=.75:
  return 'Overall Preference'
 return text

def local_tie_option(text,score):
 """Only for an enclosed real button, with two independent scale votes."""
 name=option_name(text)
 if name:return name
 if score<.8:return None
 words=re.fullmatch(r'\s*([a-z]{3,6})\s+(good|bad)\s*',text.lower())
 # Cursor damage is allowed in 'Both'; the distinguishing Good/Bad word
 # must remain literal. Never apply this to tooltip prose or whole-page text.
 from difflib import SequenceMatcher
 if words and SequenceMatcher(None,words[1],'both').ratio()>=.6:
  return 'Both '+words[2].title()
 if re.sub('[^a-z]','',text.lower())=='bothggnd' and score>=.9:return 'Both Good'
 return None

def recover_option_lines(detector,image,lines):
 rows=dimensions_from_lines(lines,image.shape)
 detector.v2_option_recovery_debug={'row_counts':[len(r['options']) for r in rows],'controls':[]}
 if len(rows)!=1 or rows[0]['key']!='overall' or len(rows[0]['options'])>=4:return lines
 row=rows[0];boxes=list(row['options'].values())
 if len(boxes)<2:return lines
 from conversation_form import form_roi
 roi=form_roi(image);height=max(box[3] for box in boxes)
 left=max(0,min(box[0] for box in boxes)-height*2)
 right=min(image.shape[1],roi[0]+roi[2] if roi else image.shape[1])
 top=max(0,min(box[1] for box in boxes)-height)
 bottom=min(image.shape[0],max(box[1]+box[3] for box in boxes)+height)
 if right<=left:return lines
 scans=[]
 for scale in (2,3):
  crop=cv2.resize(image[top:bottom,left:right],None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
  found={}
  for q,t,s in detector.ui_lines(crop,max_aspect=30):
   name=option_name(t)
   if name and s>=.8:
    points=np.asarray(q)/scale+[left,top]
    if name not in found:found[name]=(points,t,float(s))
  scans.append(found)
 result=list(lines)
 for name,first in scans[0].items():
  second=scans[1].get(name)
  if name not in row['options'] and second and np.max(np.abs(first[0]-second[0]))<=6:
   result.append((first[0],first[1],min(first[2],second[2])))
 # Selected pale-gray text can disappear from detection entirely. Read the
 # actual enclosed row controls directly; two recognition scales must agree.
 known={option_name(t) for _,t,s in result if s>=.8}
 band=image[top:bottom,left:right]
 contours,_=cv2.findContours(cv2.Canny(band,8,30),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
 candidates=set(contour_bounds(c) for c in contours)
 from rating_reader import button_region
 for q,t,s in lines:
  if s>=.8 and re.match(r'^\s*Both\b',t,re.I) and option_name(t) is None:
   points=np.asarray(q);a,b=points.min(axis=0);c,e=points.max(axis=0)
   if not top<=b<e<=bottom:continue
   border=button_region(image,(int(a),int(b),int(c-a),int(e-b)))
   if border:candidates.add((border[0]-left,border[1]-top,border[2],border[3]))
 for x,y,w,h in sorted(candidates):
  if not (35<=w<=image.shape[1]*.15 and 18<=h<=height*2.5):continue
  if abs(y+top+h/2-np.median([b[1]+b[3]/2 for b in boxes]))>height:continue
  crop=band[y+3:y+h-3,x+3:x+w-3]
  if not crop.size:continue
  votes=[]
  raw_votes=[]
  for scale in (2,4):
   values,_=detector.ocr(cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR),use_det=False,use_cls=False)
   reads=[]
   for t,s in values or ():
    name=local_tie_option(t,s)
    if name and s>=.8:reads.append((name,t,float(s)))
   raw_votes.append([{'text':t,'score':float(s)} for t,s in values or ()])
   votes.append(reads[0] if len(reads)==1 else None)
  detector.v2_option_recovery_debug['controls'].append({'box':[x+left,y+top,w,h],'reads':raw_votes})
  if votes[0] and votes[1] and votes[0][0]==votes[1][0] and votes[0][0] not in known:
   name,t,score=votes[0];a,b=x+left+3,y+top+3
   q=np.array([[a,b],[a+w-6,b],[a+w-6,b+h-6],[a,b+h-6]])
   result.append((q,name,min(score,votes[1][2])));known.add(name)
   detector.v2_local_option_reads={'canonical':name,'actual_control_box':[x+left,y+top,w,h],
       'reads':raw_votes,'method':'two_scaled_actual_control_reads_exact_registered_alias_only'}
 return result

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
    original=t;t=overall_label(t,s)
    if original!=t:
     detector.v2_row_label_alias={'observed':original,'matched':t,'preference_literal':True}
    q=np.asarray(q)/scale;left,top=q.min(axis=0);right,bottom=q.max(axis=0)
    if (right-left)/max(1,bottom-top)<=24 or is_overall_rationale_heading(t) or phrase_match(t,'judge how it is spoken')>=.8:result.append((q,t,s))
   return result
  scale=.5 if image.shape[1]>=1600 else 1
  lines=at_scale(scale);native=None
  text=' '.join(t for _,t,s in lines if s>=.6)
  # A failed half-size heading read is not evidence that this is above/below
  # the form. Remote codec softening can erase EVERY useful anchor at .5x.
  if scale!=1 and phrase_match(text,'overall preference')<.8:
   native=at_scale(1)
   anchors=('overall preference','rationale','conversation A','conversation B','cannot evaluate this pair')
   def support(rows):
    words=' '.join(t for _,t,s in rows if s>=.6)
    return sum(phrase_match(words,label)>=.8 for label in anchors)
   if support(native)>=support(lines):lines=native
   text=' '.join(t for _,t,s in lines if s>=.6)
  if phrase_match(text,'overall preference')<.8:return lines
  def option_count(items):
   rows=dimensions_from_lines(items,image.shape)
   return max((len(r['options']) for r in rows if r['key']=='overall'),default=0)
  if option_count(lines)<4:
   if native is None:native=at_scale(1)
   if option_count(native)>option_count(lines):lines=native
   if option_count(lines)<4:lines=recover_option_lines(detector,image,lines)
  extra=[r for r in lines if r[2]>=.8 and is_overall_rationale_heading(r[1])]
  extra=[reread_heading(detector,image,r) if is_overall_rationale_heading(r[1]) else r for r in extra]
  if any(is_overall_rationale_heading(t) for _,t,s in extra):lines=[r for r in lines if not is_overall_rationale_heading(r[1])]
  existing={t for _,t,s in lines}
  return list(lines)+[r for r in extra if r[1] not in existing]
 detector.rating_lines=read;detector._v2_rating_lines_original=original
 return original
