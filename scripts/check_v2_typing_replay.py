"""Replay the real character loop with a virtual keyboard, never desktop input."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tests.test_v2_typing import NaturalTypingTests
test=NaturalTypingTests()
text="B sounds a little hesitant when moving on to a solution, so I'd pick conversation A."
rows=[]
for seed in range(100):
    actual,keys,seconds=test.replay(text,seed)
    rows.append({'seed':seed,'exact':actual==text,'corrections':keys.count(8),'planned_wait_seconds':seconds})
report={'passed':all(x['exact'] and x['corrections']<=2 for x in rows),
 'scope':'production per-key loop, virtual keyboard; actual transport and physical waits omitted',
 'characters':len(text),'samples':100,
 'min_wait':min(x['planned_wait_seconds'] for x in rows),'max_wait':max(x['planned_wait_seconds'] for x in rows),
 'correction_distribution':{str(n):sum(x['corrections']==n for x in rows) for n in range(3)},
 'rows':rows,'desktop_input_sent':False}
(ROOT/'artifacts/dec07_typing_replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='rows'}))
if not report['passed']:raise SystemExit(1)
