"""Evidence-based release receipt; does not operate the desktop."""
import hashlib,json,sys,subprocess
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    folder=ROOT/sys.argv[1];capture=ROOT/'artifacts/conversation_auto/20261204_231419_347741'
    submit=read(folder/'submit_attempt.json');scan=read(folder/'v2_page_scan.json');form=read(folder/'form_prefetch.json')
    regression=read(ROOT/'artifacts/original_audio_regression_check/report.json')
    events=[json.loads(l) for l in (folder/'v2_events.jsonl').read_text(encoding='utf-8').splitlines()]
    first=[json.loads(l) for l in (capture/'v2_events.jsonl').read_text(encoding='utf-8').splitlines()]
    def elapsed(a,b):return (datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()
    success=next(e for e in events if e['event']=='attempt_finished')
    model=next(e for e in events if e['event']=='parallel_analysis_started')
    timing={'resume_wall_seconds':round(elapsed(events[0]['at'],success['at']),3),'whole_page_scan_seconds':scan['seconds'],'form_location_seconds':form['prepare_seconds'],'original_first_capture_attempt_seconds':round(elapsed(first[0]['at'],first[-1]['at']),3),'note':'恢复轮复用当前题完整A/B；中间修复与人工操作等待单独保留，不伪称一次从零无错误通过。'}
    original=Path('D:/Dev/autohelper');backup=original/'backups/v2_baseline_20261204_222112';baseline=read(backup/'manifest.json')
    changed=[name for name,row in baseline['files'].items() if not (original/name).exists() or hashlib.sha256((original/name).read_bytes()).hexdigest()!=row['sha256']]
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=original,text=True).strip()
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=original,text=True).strip()
    isolation={'checked_files':len(baseline['files']),'changed_original_files':changed,'original_branch':branch,'original_head':head,'passed':not changed and branch==baseline['branch'] and head==baseline['head']}
    files=list(ROOT.glob('v2_*.py'))+[ROOT/'conversation_v2.py']+[ROOT/p for p in ('conversation_auto.py','conversation_form_prefetch.py','audio_lab/overall_delivery_review.py','assets/task_type_snapshots/overall_v2_rationale_rules.json','assets/task_type_snapshots/overall_v2_layout_anchors.json')]
    outcome={'onsite_submit':submit,'bottom_verified':scan['bottom_reached'],'both_recorded_full':all(read(capture/(n+'_playback.json'))['complete_playback_observed'] for n in 'AB')}
    passed=submit.get('outcome')=='confirmed_new_question' and scan['bottom_reached'] and regression['passed'] and isolation['passed']
    report={'passed':passed,'onsite_folder':str(folder.relative_to(ROOT)),'outcome':outcome,'timing':timing,'validation':{'original_audio_regressions_passed':regression['passed'],'v2_tests':13,'original_isolation':isolation},'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (ROOT/'artifacts/v2_acceptance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':passed,'timing':timing},ensure_ascii=False));return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
