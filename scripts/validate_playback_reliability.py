"""Repeatable offline playback/recovery gate; never sends desktop input."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MODULES='''rationale_prepress question_progress compact_clock short_polling ab_handover playback_observation
playback_transition terminal_ocr duration_oct22 oct28_sparse_end
native_timeline_state player_clock_templates single_player_repair
recorded_tail_boundary terminal_silence short_listen short_pause_recovery
automatic_recovery capture_timing observed_segments nov15_offline_repairs
nov12_reliability stop_reliability continuous_runner round_handover
window_reconnect player_layout_tracking adaptive_style_schema gpu_reprobe
runtime_startup_preflight gpu_runtime context_reuse transcript_coverage
decision_engine same_rating_dialog remote_ratings form_variants
unrecognized_rating_items submission_repair ab_naturalness_form
reference_scroll_recovery reference_runtime_reporting reference_cpu_model reference_decision reference_speed native_model_errors speaker_identity
conversation_reference conversation_continuous_mode conversation_startup_recovery
conversation_record_pipeline_offline conversation_capture_evidence conversation_recording_resume
conversation_player_read direct_submit nov16_ab_audit conversation_capture_reset
nov4_original_reset conversation_start parallel_replay_rationale
overall_delivery_bridge overall_only_form grounded_comment_writer review_variant_routing cpu_audio_route
conversation_rationale rationale_review_resume owned_tail_repair textarea_reflow'''.split()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/nov16_validation')
    args=parser.parse_args()
    folder=args.output
    folder.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    files=['playback.py','workflow.py','audio_lab/observed_segments.py',
           'audio_lab/segment_session.py','audio_lab/capture_recovery.py',
           'same_rating_dialog.py','integrated_app.py','remote_ratings.py','continuous_runner.py',
           'conversation_auto.py','conversation_reference.py','conversation_startup.py',
           'compact_ui.py','audio_lab/runtime_health.py','audio_lab/reference_pipeline.py',
           'audio_lab/reference_role_review.py','audio_lab/conversation_review.py',
           'audio_lab/gemma_audio_probe.py','audio_lab/direct_delivery_notes.py','model_process.py','fault_guard.py',
           'audio_lab/audio_only_processor.py','conversation_replay.py',
           'audio_lab/speaker_verification.py','audio_lab/speaker_identity_review.py',
           'audio_lab/overall_delivery_review.py','audio_lab/direct_delivery_notes.py',
           'conversation_comment_writer.py','conversation_rationale.py','conversation_form.py','conversation_resume.py']
    before={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_'+m for m in MODULES])
    # Imported test classes can appear in multiple modules. Run each case once.
    seen=set()
    def unique(group):
        for item in group:
            if isinstance(item,unittest.TestSuite):yield from unique(item)
            elif item.id() not in seen:
                seen.add(item.id());yield item
    suite=unittest.TestSuite(unique(suite))
    with (folder/'complete_regression.log').open('w',encoding='utf-8') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    after={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    report={'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
            'skipped':len(result.skipped),'passed':result.wasSuccessful() and before==after,
            'code_unchanged_during_validation':before==after,
            'seconds':round(time.monotonic()-started,2),'desktop_input_sent':False,
            'live_continuity_verified':False,
            'sha256':after}
    (folder/'complete_regression.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
    sys.exit(0 if report['passed'] else 1)
