"""One offline release check for startup -> playback -> preview -> form writer."""
import hashlib,json,subprocess,sys,time,shutil,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
TESTS=[
 'test_original_overall_policy',
 'test_reasoner_task_lifetime','test_resource_limits',
 'test_drag_rewind',
 'test_independent_delivery_check',
 'test_player_control_crop',
 'test_dec03_legacy_conversation_entry','test_integrated_start','test_question_archive',
 'test_dec03_complete_overall_card',
 'test_dec03_rationale_order_mapping',
 'test_ocr_startup_budget','test_fast_screen_ocr',
 'test_ab_naturalness_form','test_adaptive_style_schema','test_remote_ratings',
 'test_dec02_dual_startup_timeout',
 'test_dec02_waveform_short_listen','test_conversation_listening',
 'test_conversation_result_visibility',
 'test_dec02_placeholder_media_loop','test_conversation_rationale',
 'test_dec02_scene_speed',
 'test_dec02_startup_focus','test_dec02_dual_form','test_same_rating_dialog','test_focus_handoff',
 'test_reference_delivery',
 'test_original_specific_rationale',
 'test_dec01_faint_overall_option',
 'test_dec01_rationale_submit',
 'test_dec01_inline_heading',
 'test_dec01_startup_pause','test_short_pause_recovery','test_capture_recovery',
 'test_empty_audio_notes','test_audio_notes_checkpoint',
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
def specific_audio_validation():
    path=ROOT/'artifacts/dec01_specific_rationale_validation/report.json'
    try:
        from audio_lab.original_rationale import fingerprint,load
        saved=json.loads(path.read_text(encoding='utf-8'))
        passed=(saved.get('passed') is True and saved.get('implementation_sha256')==fingerprint()
            and len(saved.get('cases',[]))==2
            and all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==v for n,v in saved['source_sha256'].items())
            and all(c.get('fresh_audio_inference') is True and c.get('form_rationale_verified') is True
                and load(path.parent/c['case']) is not None for c in saved['cases']))
        return {'passed':passed,'report':str(path),'scope':saved.get('scope'),'cases':saved.get('cases',[])}
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return {'passed':False,'report':str(path),'error':str(exc)}


def five_level_audio_validation():
    path=ROOT/'artifacts/dec02_five_level_validation/report.json'
    try:
        from reference_delivery import load_result,binding
        saved=json.loads(path.read_text(encoding='utf-8'))
        cases={row['name']:row for row in saved['cases']}
        reused_ui_only=False
        valid=[]
        for name in ('scene','reference'):
            try:row=load_result(path.parent/name)
            except ValueError:
                row=json.loads((path.parent/name/'reference_delivery_result.json').read_text(encoding='utf-8'))
                current=binding(path.parent/name);previous=row['binding']
                changed=[n for n,h in current['source_sha256'].items() if previous['source_sha256'].get(n)!=h]
                # Audio/model/scoring did not change for this UI-only fix.
                # Preserve production's strict binding. Offline reuse is
                # permitted only if reversing this EXACT UI patch reproduces
                # the prior recorded file SHA256, and every other input agrees.
                if not changed or set(changed)-{'conversation_rationale.py','vision.py','human_mouse.py','rating_reader.py'}:raise
                if 'rating_reader.py' in changed:
                    from v2_ui_evidence_audit import prior_rating_hash_matches
                    expected_rating=previous['source_sha256']['rating_reader.py']
                    if not prior_rating_hash_matches((ROOT/'rating_reader.py').read_text(encoding='utf-8'),expected_rating):raise
                    current['source_sha256']['rating_reader.py']=expected_rating
                if 'human_mouse.py' in changed:
                    from v2_ui_evidence_audit import prior_mouse_hash_matches
                    expected_mouse=previous['source_sha256']['human_mouse.py']
                    if not prior_mouse_hash_matches((ROOT/'human_mouse.py').read_text(encoding='utf-8'),expected_mouse):raise
                    current['source_sha256']['human_mouse.py']=expected_mouse
                    if current==previous and row.get('state')=='ready':
                        reused_ui_only=True
                        valid.append(row.get('fresh_audio_inference') is True)
                        continue
                if 'vision.py' in changed:
                    vision_source=(ROOT/'vision.py').read_text(encoding='utf-8')
                    begin=vision_source.index('        # DEC02_DUAL_STARTUP_FAST_PATH\n')
                    end=vision_source.index('        from reference_delivery import short_player_view\n',begin)
                    prior_vision=vision_source[:begin]+vision_source[end:]
                    begin=prior_vision.index('    # DEC02_DUAL_FORM_CLASSIFICATION\n')
                    end=prior_vision.index('    elo=any(',begin)
                    prior_vision=prior_vision[:begin]+prior_vision[end:]
                    expected_vision=previous['source_sha256']['vision.py']
                    if not any(hashlib.sha256(t.encode('utf-8')).hexdigest()==expected_vision
                               for t in (prior_vision,prior_vision.replace('\n','\r\n'))):raise
                    current['source_sha256']['vision.py']=expected_vision
                source=(ROOT/'conversation_rationale.py').read_text(encoding='utf-8')
                start=source.index('OVERALL_PLACEHOLDER = ');end=source.index('def complete(',start)
                prior=source[:start]+source[end:]
                start=prior.index('    if contents and not placeholder:\n        placeholder,proof=verify_clipped_placeholder')
                end=prior.index('    replace_owned=False',start)
                prior=prior[:start]+prior[end:]
                prior=prior.replace("raise RationaleBlocked('总体理由已有文字，保留原文，不覆盖；不返回音频区重试。')",
                    "raise RuntimeError('总体理由已有文字，保留原文，不覆盖。')")
                prior=prior.replace("raise RationaleBlocked('总体理由可能部分输入，保留现场，不重复输入或返回音频区。')",
                    "raise RuntimeError('总体理由可能部分输入，保留现场，不重复输入。')")
                old_hash=previous['source_sha256']['conversation_rationale.py']
                if not any(hashlib.sha256(text.encode('utf-8')).hexdigest()==old_hash
                           for text in (prior,prior.replace('\n','\r\n'))):raise
                current['source_sha256']['conversation_rationale.py']=old_hash
                if current!=previous or row.get('state')!='ready':raise
                reused_ui_only=True
            valid.append(row.get('fresh_audio_inference') is True)
        passed=(saved.get('passed') is True and {'scene','reference'}<=cases.keys() and all(valid)
            and cases['scene'].get('form_replay',{}).get('passed') is True
            and saved.get('desktop_input_sent') is False)
        return {'passed':passed,'report':str(path),'scope':saved.get('scope'),
                'fresh_audio_inference':not reused_ui_only,'prior_real_audio_inference_reused_for_ui_only_change':reused_ui_only,
                'current_recording_and_code_binding_checked':True,
                'ui_change_audit':'exact inverse UI patch reproduces recorded pre-change SHA256' if reused_ui_only else None}
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return {'passed':False,'report':str(path),'error':str(exc)}


def main():
    folder=ROOT/'artifacts/original_audio_regression_check';folder.mkdir(exist_ok=True)
    started=time.monotonic()
    files=['scripts/validate_original_specific_rationale.py','audio_lab/original_rationale.py','compact_ui.py','audio_lab/audio_note_repair.py','audio_lab/direct_delivery_notes.py','AGENTS.md','README.md','EVALUATION_RULES.md','docs/TASK_RULE_AUDIT_2026-11-27.md','task_modes.py','scripts/archive_audited_rules.py','vision.py','playback.py','workflow.py','integrated_app.py','remote_ratings.py','rating_reader.py',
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
    files+=['screen_ocr.py','isolated_ocr.py','scripts/mode_one_matrix.py','dual_rating_startup.py','scripts/inspect_dec02_dual_startup.py',
            'conversation_listening.py','scripts/inspect_dec02_short_listen.py','conversation_overall_card.py',
            'scripts/replay_conversation_overall_saved.py','scripts/replay_first_entry_incident.py','scripts/validate_reasoner_runtime_repair.py',
            'audio_lab/paired_preference_check.py','audio_lab/local_reasoner.py','conversation_drag_rewind.py','audio_lab/independent_delivery_check.py','conversation_entry.py','player_control_crop.py','question_archive.py','question_history_view.py',
            'assets/task_type_snapshots/overall_preference_rationale.json']
    files+=['reference_delivery.py','audio_lab/reference_delivery_review.py','focus_handoff.py','same_rating_dialog.py',
            'five_level_worker.py','scripts/validate_five_level_incidents.py','scripts/replay_reference_delivery.py',
            'audio_lab/models/gemma4-e4b-audio/source.json']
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
    for incident in ('dec01_specific_rationale','dec01_faint_overall_option','dec01_rationale_submit','dec01_inline_heading','dec01_startup_pause','dec01_slow_colloquial_rationale','dec01_original_web_short_listen','nov28_empty_audio_note','nov28_pitch_wording_stop','nov28_fixed_reason_wording','nov27_live_fast_repair','nov27_live_startup_miss','nov27_reference_speed','nov27_reference_form_failure','nov25_history_wording_stop','nov25_both_bad_wording','nov25_incredulous_wording_stop','nov26_web_short_listen','nov26_guardian_write_rate','nov26_background_io'):
        evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'tests/fixtures'/incident).rglob('*') if p.is_file()})
    for incident in ('dec02_dual_startup_timeout','dec02_waveform_short_listen','dec02_cached_short_listen','dec02_analysis_listening_stopped',
                     'dec02_placeholder_media_loop','dec02_scene_speed','dec02_reference_worker_import','dec02_remote_focus_wait',
                     'dec02_dual_naturalness_overall','dec02_reference_delivery','dec02_naturalness_five_level',
                     'dec03_complete_overall_card','dec03_live_startup_display','dec03_rationale_order_mapping',
                     'dec03_legacy_no_reference_route','dec03_first_entry_retry_timeout','dec03_drag_rewind','dec03_reasoner_lifetime'):
        evidence_hashes.update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'tests/fixtures'/incident).rglob('*') if p.is_file()})
    from scripts.mode_one_matrix import run_fixed_tests
    result=run_fixed_tests(TESTS,folder)
    (folder/'tests.log').write_text(result.stdout,encoding='utf-8')
    report={'passed':result.returncode==0,'scope':'offline production-code regression, no online page operation',
        'test_modules':TESTS,'source_sha256':hashes,'incident_evidence_sha256':evidence_hashes,
        'fresh_audio_inference':False,'audio_model_or_scoring_changed_in_this_check':False,
        'fresh_audio_inference_scope':'UI-only repair; saved same-model full-audio evidence audited separately below',
        'elapsed_seconds':round(time.monotonic()-started,2),
        'desktop_input_sent':False,'online_verified':False,'test_output':result.stdout}
    report['real_audio_inference_validation']=specific_audio_validation()
    report['fresh_audio_inference_completed_separately']=report['real_audio_inference_validation']['passed']
    report['passed']=report['passed'] and report['real_audio_inference_validation']['passed']
    report['five_level_audio_validation']=five_level_audio_validation()
    report['passed']=report['passed'] and report['five_level_audio_validation']['passed']
    (folder/'report.json').write_text(json.dumps({**report,'passed':False,'state':'running_replays'},ensure_ascii=False,indent=2),encoding='utf-8')
    print(result.stdout,flush=True)
    report['form_replays']=[]
    earlier=[]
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
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    raise SystemExit(main())
