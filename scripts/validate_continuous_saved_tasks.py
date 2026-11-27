"""Continuous controller validation using recorded candidates and virtual UI."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    from tests.offline_conversation_backend import run_case
    out=ROOT/'artifacts/detailed_continuous_replay';out.mkdir(exist_ok=True);rows=[]
    for scenario,count in [('normal',9),('combined',6),('unknown_submit',1)]:
        began=time.monotonic();r=run_case(out/(scenario+'_'+str(time.time_ns())),scenario,count);r['wall_seconds']=time.monotonic()-began
        rows.append(r)
        (out/'report.json').write_text(json.dumps({'cases':rows,'native_input':False,
            'models':'recorded candidates; fresh inference separately exercised by detailed_reference_replay',
            'all_passed':all(x['passed'] for x in rows)},ensure_ascii=False,indent=2),encoding='utf-8')
        print({k:v for k,v in r.items() if k!='actions'},flush=True)
    if not all(x['passed'] for x in rows):raise RuntimeError('Continuous replay did not pass')


if __name__=='__main__':main()
