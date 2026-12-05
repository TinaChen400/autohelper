"""Reuse verified whole-page evidence only within the exact current task."""
import hashlib,json,shutil,time
from pathlib import Path
import cv2,numpy as np

def restore(flow,identity,view,began):
 source=getattr(flow,'scan_resume_source',None) or getattr(flow,'capture_resume_source',None) or getattr(flow,'resume_source',None)
 if not isinstance(source,(str,Path)):return False
 source=Path(source);p=source/'v2_page_scan.json'
 if not p.exists():return False
 try:
  old=json.loads(p.read_text(encoding='utf-8'))
  if old['identity']!=dict(identity) or not old['bottom_reached'] or not old['recognition']['accepted']:return False
  for row in old['views']:
   path=source/row['image']
   if path.parent!=source or hashlib.sha256(path.read_bytes()).hexdigest()!=row['image_sha256']:return False
  if not (source/'v2_page_bottom.png').exists():return False
 except (OSError,ValueError,KeyError,TypeError):return False
 for row in old['views']:shutil.copy2(source/row['image'],flow.folder/row['image'])
 shutil.copy2(source/'v2_page_bottom.png',flow.folder/'v2_page_bottom.png')
 cv2.imwrite(str(flow.folder/'v2_recovery_current_top.png'),view[0])
 report={**old,'source_scan':str(source),'reused_same_question_scan':True,
   'source_scan_seconds':old['seconds'],'seconds':time.monotonic()-began,
   'click_coordinates_reused':False,'actual_form_must_still_be_confirmed':True}
 (flow.folder/'v2_page_scan.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 flow.v2_scan_report=report;flow.expected_start_identity=tuple(identity)
 (flow.folder/'v2_initial_observation.json').write_text(json.dumps({'identity':list(identity),
  'lines':[{'text':t,'score':float(s),'box':np.asarray(q).tolist()} for q,t,s in view[1]],
  'schema_guard_complete':False,'reused_whole_page_evidence':str(source)},ensure_ascii=False),encoding='utf-8')
 flow.log('same_question_scan_restored',source=str(source),seconds=report['seconds'],source_scan_seconds=old['seconds'],actual_form_confirmation_pending=True)
 return True
