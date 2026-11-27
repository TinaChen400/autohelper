"""Reread archived Arena frames; never loads a browser or native input."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 import cv2
 from vision import Detector
 from arena_native import inspect
 from audio_lab.durable_io import write_json
 from audio_lab.local_service import ensure_service
 try:
  service=ensure_service(ROOT,startup_timeout=45)
  print(json.dumps({'local_service':service}),flush=True)
 except RuntimeError as exc:
  write_json(ROOT/'artifacts/all_modes_offline_20261115/arena_saved_frames.json',
             {'rows':[],'native_input_sent':False,'live_behavior_tested':False,
              'service_error':str(exc),'inventory_qualified':False})
  print(str(exc),flush=True)
  return
 detector=Detector();detector.arena_small_text=True
 rows=[]
 for filename in ('sample10_cached.jpg','sample10_preview.jpg'):
  p=ROOT/'artifacts/arena_offline_real_20261110'/filename
  digest=hashlib.sha256(p.read_bytes()).hexdigest()
  try:
   s=inspect(detector,cv2.imread(str(p)))
   row={'file':filename,'tabs':sorted(s[1]),'prompt_characters':len(s[3]),'criteria':s[6],
        'assets':list(s[8]),'inventory_complete':bool(len(s[1])==2 and s[3] and s[6]),
        'scope':'saved frame recognition, not behavioral preview acceptance'}
  except Exception as exc:row={'file':filename,'inventory_complete':False,'error':str(exc)}
  row['source_unchanged']=hashlib.sha256(p.read_bytes()).hexdigest()==digest
  rows.append(row);print(json.dumps(row,ensure_ascii=True),flush=True)
 write_json(ROOT/'artifacts/all_modes_offline_20261115/arena_saved_frames.json',{'rows':rows,'native_input_sent':False,'live_behavior_tested':False})


if __name__=='__main__':main()
