"""Sequential saved-recording model reruns; never operate the live assistant."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
SOURCES=('20261104_082304_954561','20261104_083921_347396','20261104_084844_443671')


def main():
    folder=ROOT/'artifacts'/('offline_multiround_models_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    folder.mkdir();results=[]
    print('batch_output='+str(folder),flush=True)
    for source in SOURCES:
        with (folder/(source+'.log')).open('w',encoding='utf-8') as log:
            result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-X','utf8',
                str(ROOT/'scripts/validate_saved_conversation_nov4.py'),'--source',
                str(ROOT/'artifacts/conversation_auto'/source)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                timeout=400,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        report=json.loads((ROOT/'artifacts/offline_conversation_latest.json').read_text(encoding='utf-8'))
        if Path(report['source']).name!=source:raise RuntimeError('Stale model report; source mismatch')
        results.append(report)
        summary={'source':source,'returncode':result.returncode,'state':report.get('state'),
                 'seconds':report.get('timing',{}).get('total_seconds'),
                 'unchanged':report.get('source_files_unchanged')}
        print(json.dumps(summary),flush=True)
        payload={'scope':'saved complete recordings only','real_ui_operated':False,'live_submitted':False,
                 'sources':results,'all_sources_unchanged':all(r['source_files_unchanged'] for r in results)}
        (folder/'report.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
        (ROOT/'artifacts/offline_multiround_models_latest.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
        if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
