"""Revalidate only the failed auxiliary evidence; preserve the full run."""
import sys,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 from scripts.check_original_audio_regressions import five_level_audio_validation
 started=time.monotonic();source=ROOT/'artifacts/dec06_natural_typing_failed_full_report.json'
 old=json.loads(source.read_text(encoding='utf-8'))
 def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 from v2_ui_evidence_audit import prior_checker_hash_matches
 checker='scripts/check_original_audio_regressions.py'
 unchanged=all(sha(ROOT/n)==h for n,h in old['source_sha256'].items() if n!=checker)
 validator_audited=prior_checker_hash_matches((ROOT/checker).read_text(encoding='utf-8'),old['source_sha256'][checker])
 assert validator_audited
 assert old['mechanical_regression_passed'] and old['rationale_style_passed'] and unchanged
 assert old['real_audio_inference_validation']['passed'] and old['source_unchanged_during_check']
 evidence=five_level_audio_validation()
 passed=evidence['passed'] and unchanged
 report={k:v for k,v in old.items() if k!='test_output'}
 report.update(passed=passed,state='passed' if passed else 'failed',five_level_audio_validation=evidence,
  scope='composite acceptance: unchanged successful 618-test run and three form replays plus only the failed UI-evidence check revalidated; not another full run',
  full_suite_rerun=False,original_failed_report=str(source.relative_to(ROOT)),original_failed_report_sha256=sha(source),
  original_core_production_source_still_unchanged=unchanged,validator_change_exact_inverse_verified=validator_audited,
  auxiliary_revalidation_seconds=time.monotonic()-started,
  validator_sha256={n:sha(ROOT/n) for n in ('scripts/check_original_audio_regressions.py','v2_ui_evidence_audit.py')})
 out=ROOT/'artifacts/dec06_natural_typing_final_acceptance.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'passed':passed,'elapsed_seconds':old['elapsed_seconds'],'auxiliary_revalidation_seconds':report['auxiliary_revalidation_seconds'],
                   'full_suite_rerun':False,'report':str(out.relative_to(ROOT))},ensure_ascii=False))
 return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
