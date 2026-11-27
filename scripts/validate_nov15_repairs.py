"""Offline Nov 15 regression; never attaches to a live window."""
import json,sys,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MODULES=['adaptive_style_schema','gpu_reprobe','runtime_startup_preflight','gpu_runtime','context_reuse','transcript_coverage','decision_engine','nov15_offline_repairs','observed_segments','capture_timing','terminal_silence','single_player_repair','recorded_tail_boundary','same_rating_dialog','remote_ratings','form_variants','unrecognized_rating_items','continuous_runner','submission_repair','ab_naturalness_form']
if __name__=='__main__':
 started=time.monotonic()
 suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_'+m for m in MODULES])
 with (ROOT/'artifacts/nov15_repairs_tests.log').open('w',encoding='utf-8') as f:
  result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
 report={'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'passed':result.wasSuccessful(),'seconds':round(time.monotonic()-started,2),'window_input_sent':False,'live_submission_tested':False}
 (ROOT/'artifacts/nov15_repairs_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps(report),flush=True)
 sys.exit(0 if result.wasSuccessful() else 1)
