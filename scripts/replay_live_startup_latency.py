"""Replay a live timing receipt, including waits before flow identification."""
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]

def audit(folder,budget=20):
    folder=Path(folder)
    start=json.loads((folder/'start_clicked.json').read_text(encoding='utf-8'))
    click=json.loads((folder/'first_reference_click.json').read_text(encoding='utf-8'))
    elapsed=(datetime.fromisoformat(click['at'].replace('Z','+00:00'))-
             datetime.fromisoformat(start['start_clicked_at'].replace('Z','+00:00'))).total_seconds()
    return {'passed':0<=elapsed<=budget,'seconds_from_start_click':round(elapsed,3),
        'budget_seconds':budget,'includes_service_and_guard_wait':True,
        'clock_source':'UI Start request to actual reference click completion',
        'scope':'saved live event receipt; no page operation; not a repaired-flow test'}

if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'tests/fixtures/nov27_live_startup_miss'
    result=audit(folder);print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['passed'] else 1)
