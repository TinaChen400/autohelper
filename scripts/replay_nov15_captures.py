import sys,json,tempfile,shutil,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.segment_session import segment
root=Path('audio_lab/sessions');results=[]
for source in sorted(root.glob('integrated_session_20261115*/**/whole.wav')):
 p=source.parent
 if not (p/'timeline.jsonl').exists():continue
 names=['whole.wav','timeline.jsonl','session.json','capture_status.json','end_frame_confirmation.json','capture_end_frame.png','origin_page.png','player_repair.json']
 hashes={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in names if (p/n).exists()}
 with tempfile.TemporaryDirectory(dir='artifacts') as t:
  for n in hashes:shutil.copy2(p/n,Path(t)/n)
  if (p/'player_repairs').is_dir():shutil.copytree(p/'player_repairs',Path(t)/'player_repairs')
  try:
   m=segment(t);r={'source':str(p),'accepted':True,'bounds':m['bounds_seconds'],
      'separate_clock_domains':m.get('separate_clock_domains',False)}
  except Exception as e:r={'source':str(p),'accepted':False,'error':str(e)}
 r['source_unchanged']=all(hashlib.sha256((p/n).read_bytes()).hexdigest()==v for n,v in hashes.items())
 results.append(r);print(json.dumps(r,ensure_ascii=False),flush=True)
Path('artifacts/nov15_capture_replay.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
