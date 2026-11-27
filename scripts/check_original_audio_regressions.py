"""One offline release check for startup -> playback -> preview -> form writer."""
import hashlib,json,subprocess,sys,time,shutil,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
TESTS=[
 'test_rule_scope_audit','test_task_modes','test_rationale_plain_history','test_overall_delivery_bridge',
 'test_resume_unheard_page','test_conversation_resume',
 'test_waveform_reset_incident',
 'test_start_gate_false_reject','test_conversation_start','test_conversation_activity_speed','test_conversation_startup_recovery',
 'test_web_short_listen_settle',
 'test_no_reference_analysis_observation','test_no_reference_online_failure_receipt',
 'test_no_reference_listen_first',
 'test_single_persona_screenshots',
 'test_nov27_live_b_retry_failure',
 'test_live_fast_start_repair','test_live_startup_latency_receipt',
 'test_reference_startup_speed',
 'test_reference_fixed_workflow','test_conversation_reference','test_full_seven_workflow',
 'test_reference_runtime_reporting','test_reference_cpu_model','test_persona_only_form',
 'test_conversation_record_pipeline_offline','test_nov19_reference_capture','test_nov19_reference_navigation',
 'test_reference_replay_durations','test_reference_decision',
 'test_nov27_reference_form_failure','test_reference_speed','test_form_prefetch',
 'test_background_io',
 'test_guardian_write_rate','test_fault_guard','test_longrun_safety',
 'test_timer_handover','test_timer_sentinel','test_testing_timer_policy','test_stop_reliability',
 'test_conversation_local_replay','test_rationale_background_listening',
 'test_soft_preference',
 'test_startup_marker_badge','test_auto_mode','test_regional_players','test_player_structure_memory',
 'test_pending_model_short_listen','test_direct_model_to_form','test_elo_timer_glyphs',
 'test_unknown_timer_recovery','test_observed_segments','test_legacy_rationale',
 'test_overall_only_form','test_faint_rationale_field','test_legacy_summary','test_question_progress','test_rationale_style','test_preference_variety',
 'test_nov20_b_recording_failure','test_record_origin_navigation','test_playback_start_recovery',
 'test_original_regression_acceptance',
]

def rationale_style_check(text,earlier=()):
    """Acceptance audit only: cannot invent missing audio observations."""
    failures=[]
    if not isinstance(text,str):return {'passed':False,'failures':['missing_rationale']}
    if re.search(r'\b(?:model|scores?|MOS)\b|\d+(?:\.\d+)?\s*/\s*5',text,re.I):
        failures.append('model_score_template_instead_of_direct_audio_comparison')
    if re.search(r'no specific .* (?:was|were) verified',text,re.I):
        failures.append('no_verified_question_specific_delivery_contrast')
    def normalized(value):
        value=re.sub(r'\b[AB]\b','clip',value)
        return re.sub(r'\d+(?:\.\d+)?','#',value).lower()
    if any(normalized(text)==normalized(old) for old in earlier):
        failures.append('recycled_template_across_questions')
    return {'passed':not failures,'failures':failures,
            'scope':'Wording acceptance only; not a fresh audio-quality or preference-accuracy measurement.'}
def main():
    folder=ROOT/'artifacts/original_audio_regression_check';folder.mkdir(exist_ok=True)
    started=time.monotonic()
    files=['AGENTS.md','README.md','EVALUATION_RULES.md','docs/TASK_RULE_AUDIT_2026-11-27.md','task_modes.py','scripts/archive_audited_rules.py','vision.py','playback.py','integrated_app.py','remote_ratings.py','rating_reader.py',
           'conversation_form.py','legacy_rationale.py','local_short_listen.py','justification_content.py','rationale_style.py','human_mouse.py','preference_variety.py']
    files+=['conversation_task_profile.py','assets/reference_persona_header_v1.png','assets/reference_persona_header_v1.json','conversation_fast_start.py','conversation_form_prefetch.py','audio_lab/reference_pipeline.py','conversation_reference.py','conversation_auto.py','conversation_replay.py','conversation_local_replay.py','conversation_capture_evidence.py',
            'fault_guard.py','fault_policy.py','audio_lab/durable_io.py','worker_watch.py',
            'timer_handover.py','timer_sentinel.py','stop_requests.py','phone_notify.py',
            'audio_lab/soft_preference.py','audio_lab/overall_delivery_review.py',
            'rationale_voice.py','conversation_rationale.py',
            'audio_lab/direct_overall_resolution.py',
            'scripts/check_original_audio_regressions.py','scripts/replay_nov24_overall_form.py',
            'scripts/check_reference_startup_speed.py',
            'scripts/check_no_reference_start_speed.py',
            'scripts/replay_live_startup_latency.py',
            *['tests/'+name+'.py' for name in TESTS]]
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    evidence=ROOT/'tests/fixtures/nov20_b_recording_failure'
    evidence_hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in evidence.rglob('*') if p.is_file()}
    evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('tests/fixtures/nov27_resume_unheard_page','artifacts/conversation_auto/20261127_225538_196807')
        for p in (ROOT/folder).rglob('*') if p.is_file()})
    evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('tests/fixtures/nov27_curly_apostrophe_stop','artifacts/conversation_auto/20261127_222916_214479')
        for p in (ROOT/folder).rglob('*') if p.is_file()})
    evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'tests/fixtures/nov27_waveform_reset').rglob('*') if p.is_file()})
    evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'tests/fixtures/nov27_start_gate_false_reject').rglob('*') if p.is_file()})
    evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'artifacts/conversation_auto/20261127_211713_783816').rglob('*') if p.is_file()})
    evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'tests/fixtures/nov28_no_reference_overall').rglob('*') if p.is_file()})
    evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'tests/fixtures/nov27_single_persona').rglob('*') if p.is_file()})
    evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'artifacts/conversation_auto/20261127_162438_777756').rglob('*') if p.is_file()})
    evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'artifacts/nov27_reference_persona_workflow').glob('*') if p.is_file()})
    for incident in ('nov27_live_fast_repair','nov27_live_startup_miss','nov27_reference_speed','nov27_reference_form_failure','nov25_history_wording_stop','nov25_both_bad_wording','nov25_incredulous_wording_stop','nov26_web_short_listen','nov26_guardian_write_rate','nov26_background_io'):
        evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'tests/fixtures'/incident).rglob('*') if p.is_file()})
    result=subprocess.run([sys.executable,'-m','unittest',*['tests.'+name for name in TESTS]],
        cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    (folder/'tests.log').write_text(result.stdout,encoding='utf-8')
    report={'passed':result.returncode==0,'scope':'offline production-code regression, no online page operation',
        'test_modules':TESTS,'source_sha256':hashes,'incident_evidence_sha256':evidence_hashes,
        'fresh_audio_inference':False,'audio_model_or_scoring_changed_in_this_check':False,
        'elapsed_seconds':round(time.monotonic()-started,2),
        'desktop_input_sent':False,'online_verified':False,'test_output':result.stdout}
    (folder/'report.json').write_text(json.dumps({**report,'passed':False,'state':'running_replays'},ensure_ascii=False,indent=2),encoding='utf-8')
    print(result.stdout,flush=True)
    report['form_replays']=[]
    earlier=[]
    if result.returncode==0:
        from scripts.replay_nov24_overall_form import main as replay
        cases=[('nov24_b_timer_validation','nov24_b_terminal_28.png'),
               ('nov24_1223_direct_fill_validation','nov24_1223_unlocked_form.png'),
               ('nov24_1234_direct_fill_validation','nov24_1234_overall_preterence.png')]
        for name,fixture in cases:
            source=ROOT/'artifacts'/name;target=folder/'replays'/name
            target.mkdir(parents=True,exist_ok=True)
            entry={'case':name,'fresh_model_inference':False}
            try:
                for filename in ('A.wav','B.wav','task_context.json','session.json','model_validation.json'):
                    shutil.copy2(source/filename,target/filename)
                replay(target,ROOT/'tests/fixtures'/fixture)
                entry.update(json.loads((target/'form_replay_report.json').read_text(encoding='utf-8')))
                entry['mechanical_passed']=entry['rationale_verified']
                entry['rationale_style_check']=rationale_style_check(entry.get('rationale'),earlier)
                earlier.append(entry.get('rationale',''))
                entry['passed']=entry['mechanical_passed'] and entry['rationale_style_check']['passed']
            except Exception as exc:entry.update(passed=False,error=str(exc))
            report['form_replays'].append(entry)
            report['passed']=report['passed'] and entry['passed']
    report['elapsed_seconds']=round(time.monotonic()-started,2)
    report['mechanical_regression_passed']=(result.returncode==0 and len(report['form_replays'])==3
        and all(r.get('mechanical_passed') for r in report['form_replays']))
    report['rationale_style_passed']=(len(report['form_replays'])==3
        and all(r.get('rationale_style_check',{}).get('passed') for r in report['form_replays']))
    report['source_unchanged_during_check']=all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==v for n,v in hashes.items())
    report['passed']=report['passed'] and report['source_unchanged_during_check']
    report['state']='passed' if report['passed'] else 'failed'
    (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':report['passed'],'elapsed_seconds':report['elapsed_seconds'],
                      'report':str(folder/'report.json')},ensure_ascii=False),flush=True)
    return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
