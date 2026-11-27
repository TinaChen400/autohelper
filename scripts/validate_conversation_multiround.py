"""Multi-question production control replay on saved data and virtual input."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tests.offline_conversation_backend import run_case,SOURCES


def source_hashes():
    result={}
    for source in SOURCES:
        folder=ROOT/'artifacts/conversation_auto'/source
        result[source]={name:hashlib.sha256((folder/name).read_bytes()).hexdigest()
            for name in ('A.wav','B.wav','identity.json','A_playback.json','B_playback.json','conversation_review.json')}
    return result


def main():
    folder=ROOT/'artifacts'/('offline_control_multiround_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    folder.mkdir();before=source_hashes();results=[]
    print('control_output='+str(folder),flush=True)
    for scenario in ('manual_selection','normal','lost_click','delayed','ocr_rebind','combined','unknown_submit'):
        began=time.monotonic()
        try:result=run_case(folder/scenario,scenario,1 if scenario=='unknown_submit' else 9)
        except Exception as exc:
            result={'scenario':scenario,'passed':False,'error':str(exc),'traceback':traceback.format_exc()}
        result['offline_cpu_seconds']=time.monotonic()-began
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('actions','traceback')},ensure_ascii=False),flush=True)
        report={'scope':'production run loop and fill/submit/wait functions with saved recordings/results, screenshot-derived virtual controls and injected failures',
            'real_ui_operated':False,'live_audio_recorded':False,'real_ratings_submitted':False,
            'fresh_models':'separate offline_multiround_models_latest.json; controller uses recorded model candidates bound to the original WAV hashes',
            'source_sha256_before':before,'source_sha256_after':source_hashes(),
            'cases':results,'all_passed':all(r['passed'] for r in results)}
        report['source_files_unchanged']=report['source_sha256_before']==report['source_sha256_after']
        report['all_passed']=report['all_passed'] and report['source_files_unchanged']
        (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        (ROOT/'artifacts/offline_control_multiround_latest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if not report['all_passed']:raise SystemExit(1)


if __name__=='__main__':main()
