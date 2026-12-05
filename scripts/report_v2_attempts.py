"""Collect real attempt intervals, preserving failures and supervised stops."""
import json,hashlib
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def collect():
 rows=[]
 for prefix,label in (('v2_live_dec05_full_','P'),('v2_live_dec05_fresh_','N')):
  for log in sorted((ROOT/'artifacts').glob(prefix+'*.log'),key=lambda p:int(p.stem.rsplit('_',1)[1])):
   records=[]
   for line in log.read_text(encoding='utf-8-sig',errors='replace').splitlines():
    try:records.append(json.loads(line))
    except ValueError:pass
   entry=next((r for r in records if 'folder' in r),None)
   if not entry:continue
   folder=Path(entry['folder']);path=folder/'v2_events.jsonl'
   if not path.exists():continue
   events=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
   begin=next((r for r in events if r['event']=='attempt_started'),None)
   end=next((r for r in reversed(events) if r['event'] in ('attempt_stopped','attempt_finished')),None)
   if not begin or not end:continue
   seconds=(datetime.fromisoformat(end['at'])-datetime.fromisoformat(begin['at'])).total_seconds()
   rows.append({'attempt':label+log.stem.rsplit('_',1)[1],'began':begin['at'],'ended':end['at'],
                'seconds':round(seconds,3),'folder':str(folder.relative_to(ROOT)),
                'outcome':end.get('error') or ('已确认换题' if end.get('advanced') else '未确认换题'),
                'source_at_start':begin.get('source_sha256'),'event_log_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
 return rows

if __name__=='__main__':
 rows=collect();out=ROOT/'artifacts/v2_all_attempts_2026-12-05.json'
 out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');print('attempts',len(rows),out)
