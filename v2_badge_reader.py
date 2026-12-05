"""GPU-only text recognition of large codec-softened task badges."""
import cv2,numpy as np
from rating_reader import question_marker

def native_text(detector,image,region):
 a,b,c,d=region;crop=image[b:d,a:c];votes=[];proof=[];raw=[]
 if not crop.size:return (),[],[]
 for scale in (1.,1.25):
  values,_=detector.ocr(cv2.resize(crop,None,fx=scale,fy=scale),use_det=True,use_cls=False)
  local=[]
  for quad,text,score in values or ():
   raw.append({'text':text,'score':float(score),'scale':scale})
   if score>=.85:local.append((np.asarray(quad)/scale+[a,b],text,float(score)))
  value=question_marker(local)
  if set(dict(value))=={'prompt','run'} and all(5<=len(v)<=12 for _,v in value):
   votes.append(value);proof=local
 detector.v2_badge_readings=raw
 return (votes[0],proof,raw) if len(votes)==2 and votes[0]==votes[1] else ((),[],raw)

def attach(detector):
 if hasattr(detector,'_v2_badge_reader_original'):return detector._v2_badge_reader_original
 original=detector.read_question_marker
 def read(image,*,fresh=False):
  # The shrinking correction is for an enlarged, codec-softened desktop.
  # A native-size desktop centered in wide black margins already has the
  # original pixel scale; shrinking that badge can turn 6 into 0.
  from v2_canvas import bounds
  try:native=bounds(image)[2]<image.shape[1]*.9
  except RuntimeError:return ()
  cache=getattr(detector,'_v2_native_badge_region',None)
  if native and cache and cache[0]==image.shape:
   actual,proof,_=native_text(detector,image,cache[1])
   if actual:
    detector.last_marker_lines=proof
    return actual
  marker=original(image,fresh=fresh)
  lines=getattr(detector,'last_marker_lines',()) or ()
  anchors=[np.asarray(q) for q,t,s in lines if s>=.75 and question_marker([(q,t,s)])]
  if not anchors or not callable(getattr(detector,'ocr',None)):return marker
  points=np.concatenate(anchors);a,b=np.floor(points.min(axis=0)).astype(int);c,d=np.ceil(points.max(axis=0)).astype(int)
  a,b=max(0,a-4),max(0,b-4);c,d=min(image.shape[1],c+4),min(image.shape[0],d+4)
  crop=image[b:d,a:c]
  if not (24<=crop.shape[0]<=96 if native else 32<=crop.shape[0]<=55):return marker
  if native:
   actual,proof,_=native_text(detector,image,(a,b,c,d))
   if actual:
    detector._v2_native_badge_region=(image.shape,(a,b,c,d))
    detector.last_marker_lines=proof
    return actual
   return ()
  gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY);votes=[];raw=[]
  scales=(.9,1.25) if native else (.667,.7,.725)
  for scale in scales:
   result,_=detector.ocr(cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA),use_det=False,use_cls=False)
   valid=[]
   for text,score in result or ():
    raw.append({'text':text,'score':float(score),'scale':scale})
    if score<.85:continue
    value=question_marker([(np.zeros((4,2)),text,float(score))])
    if set(dict(value))=={'prompt','run'}:valid.append(value)
   if len(valid)==1:votes.append(valid[0])
  detector.v2_badge_readings=raw
  if len(votes)==len(scales) and len(set(votes))==1:
   actual=votes[0];quad=np.array([[a,b],[c,b],[c,d],[a,d]])
   detector.last_marker_lines=[(quad,'Prompt #'+dict(actual)['prompt']+' Run #'+dict(actual)['run'],min(x['score'] for x in raw))]
   return actual
  return () if native else marker
 detector.read_question_marker=read
 detector._v2_badge_reader_original=original
 return original
