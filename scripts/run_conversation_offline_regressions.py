"""Explicit offline-only regression allowlist; native inputs are mocked by tests."""
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MODULES=(
    'test_nov4_original_reset','test_conversation_capture_reset','test_conversation_recording_resume',
    'test_conversation_auto_submit_mode','test_manual_submit_wait','test_conversation_fast_fill',
    'test_conversation_form','test_conversation_listening','test_conversation_identity_observation',
    'test_manual_resume','test_conversation_phase_handover','test_conversation_parallel_analysis',
    'test_conversation_recorded_controls','test_conversation_start','test_conversation_resume',
    'test_testing_timer_policy','test_local_conversation_safety','test_conversation_fast_recovery',
    'test_conversation_record_pipeline_offline','test_conversation_activity_speed')


def main():
    suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.'+name for name in MODULES])
    log=ROOT/'artifacts/offline_multiround_unit_tests_20261104.log'
    with log.open('w',encoding='utf-8') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    report={'run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
            'skipped':len(result.skipped),'passed':result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
            'modules':list(MODULES),'log':str(log),'real_ui_operated':False}
    (ROOT/'artifacts/offline_multiround_unit_tests_20261104.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
