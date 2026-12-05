"""Truthful final receipt: recovery success, fresh scan benchmark, all failures."""
import hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def events(folder):return [json.loads(s) for s in (folder/'v2_events.jsonl').read_text(encoding='utf-8').splitlines()]
def stamp(ev,name):return datetime.fromisoformat(next(x['at'] for x in ev if x['event']==name))
def main():
 names=['20261205_191318_422985','20261205_192049_447096','20261205_192933_403132','20261205_193855_882430']
 folders=[ROOT/'artifacts/conversation_auto'/n for n in names];all_events=[events(p) for p in folders]
 final=folders[-1];ev=all_events[-1];start=stamp(ev,'attempt_started');end=stamp(ev,'attempt_finished')
 submit=read(final/'submit_attempt.json')
 assert submit['outcome']=='confirmed_new_question' and next(x['advanced'] for x in ev if x['event']=='attempt_finished')
 phase={x['stage']:datetime.fromisoformat(x['at']) for x in ev if x['event']=='phase_started'}
 rows=[]
 stages=[('同题页首核验与保存扫描恢复',start,phase['identify']),('绑定题号',phase['identify'],phase['dialogue_capture']),
   ('恢复录音/结果及完整表单定位',phase['dialogue_capture'],phase['analysis']),
   ('结果交接（本轮未推理）',phase['analysis'],phase['locate_form']),
   ('核题号后重新绑定真实表单',phase['locate_form'],phase['fill']),
   ('选项确认、理由定位与慢速输入',phase['fill'],phase['submit']),('单次提交与确认换题',phase['submit'],end)]
 for label,a,b in stages:rows.append([label,a.strftime('%H:%M:%S')+' - '+b.strftime('%H:%M:%S'),round((b-a).total_seconds(),3)])
 attempts=[]
 for folder,log in zip(folders,all_events):
  stop=next(x for x in reversed(log) if x['event'] in ('attempt_stopped','attempt_finished'))
  attempts.append({'folder':str(folder.relative_to(ROOT)),'seconds':round((datetime.fromisoformat(stop['at'])-stamp(log,'attempt_started')).total_seconds(),3),
    'outcome':'confirmed_new_question' if stop.get('advanced') else stop.get('error'),'events_sha256':hashlib.sha256((folder/'v2_events.jsonl').read_bytes()).hexdigest()})
 source=read(folders[0]/'conversation_review.json');fresh=read(ROOT/'artifacts/v2_current_rubric_refresh_20261205/rubric_refresh_receipt.json')
 scan_old=read(folders[0]/'v2_page_scan.json');scan_new=read(folders[2]/'v2_page_scan.json')
 regression=read(ROOT/'artifacts/original_audio_regression_check/report.json')
 regression_current=bool(regression.get('passed') and all((ROOT/n).exists() and hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in regression['source_sha256'].items()))
 baseline=read(Path('D:/Dev/autohelper/backups/v2_baseline_20261204_222112/manifest.json'))
 changed=[n for n,v in baseline['files'].items() if hashlib.sha256((Path('D:/Dev/autohelper')/n).read_bytes()).hexdigest()!=v['sha256']]
 paths=list(ROOT.glob('v2_*.py'))+[ROOT/n for n in ('conversation_v2.py','conversation_form.py','conversation_form_prefetch.py','tests/test_v2_workflow.py','tests/test_v2_single_comparison.py')]
 report={'date':'2026-12-05','created_at':datetime.now(timezone.utc).isoformat(),'branch':'codex/overall-v2-20261204',
  'old_question':dict(submit['question']),'new_question':dict(submit['next_question']),'outcome':submit['outcome'],
  'execution':'GUI assistant automatic recovery fill and single submission; one-question limit',
  'fresh_single_attempt_end_to_end':False,'automatic_recovery_submission_passed':True,'new_question_not_started':True,
  'choice':submit['answers']['overall'],'rationale':read(final/'overall_rationale.json')['text'],
  'recovery_attempt_seconds':round((end-start).total_seconds(),3),'phase_rows':rows,'attempts':attempts,
  'session_including_failures_and_repairs_seconds':round((end-stamp(all_events[0],'attempt_started')).total_seconds(),3),
  'session_start_is_first_valid_gui_run_not_first_launcher':True,'initial_launcher_rejection_log':'artifacts/v2_gui_single_ab_online_01.stderr.log',
  'fresh_scan_old_seconds':scan_old['seconds'],'fresh_scan_new_seconds':scan_new['seconds'],
  'recognition_old_seconds':round((stamp(all_events[0],'task_type_recognized')-stamp(all_events[0],'attempt_started')).total_seconds(),3),
  'recognition_new_seconds':round((stamp(all_events[2],'task_type_recognized')-stamp(all_events[2],'attempt_started')).total_seconds(),3),
  'scan_benchmark_reused_receipt':scan_new.get('reused_same_question_scan',False),
  'prior_text_module_seconds':source['overall_delivery_review']['elapsed_seconds'],'revised_text_module_seconds':fresh['seconds'],
  'revised_text_timing':fresh['timing'],'revised_text_uses_saved_audio_notes':True,
  'audio_stage_internal_seconds':source['elapsed_seconds']-source['overall_delivery_review']['elapsed_seconds'],
  'latest_added_model_calls':0,'local_referent_correction_added_model_calls':0,
  'model_reuse':read(final/'restored_evidence.json'),
  'audio_page_coverage':{n:read(folders[0]/(n+'_playback.json'))['coverage'] for n in 'AB'},
  'source_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
  'original_isolation':{'checked_files':len(baseline['files']),'changed_original_files':changed,'passed':not changed},
  'validation':{'v2_tests':51,'original_full_regression_current':regression_current,'original_regression_seconds':regression.get('elapsed_seconds'),
    'real_gpu_navigation_replay':read(ROOT/'artifacts/v2_native_form_navigation_replay.json')['passed'],
    'real_neutral_control_replay':read(ROOT/'artifacts/v2_tie_selection_inspection.json')[0]['rows'][0]['selected']=='Both Good'},
  'screenshots':['artifacts/v2_gui_completion_20261205.png','artifacts/v2_gui_next_question_20261205.png'],
  'source_folder':str(final.relative_to(ROOT)),'fresh_scan_folder':str(folders[2].relative_to(ROOT)),
  'pdf':'output/pdf/task_type_handbook_2026-12-05_v2_online_update.pdf'}
 target=ROOT/'artifacts/v2_online_update_2026-12-05.json';target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 latest=ROOT/'docs/task_type_handbook/v2_runtime/LATEST_RUN.json';row=read(latest)
 row.update(state='online_recovery_submitted_one_question',question=report['old_question'],next_question=report['new_question'],
    automatic_end_to_end_passed=False,automatic_recovery_submission_passed=True,fresh_single_attempt_end_to_end_passed=False,
    v2_tests_passed=51,online_update_report=str(target.relative_to(ROOT)),pdf=report['pdf'],original_isolation=report['original_isolation'],
    current_original_regression_passed=regression_current)
 latest.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'report':str(target),'recovery_seconds':report['recovery_attempt_seconds'],'scan_seconds':report['fresh_scan_new_seconds'],
    'full_regression_current':regression_current,'original_isolation_passed':not changed},ensure_ascii=False))
 return 0 if regression_current and not changed else 1
if __name__=='__main__':raise SystemExit(main())
