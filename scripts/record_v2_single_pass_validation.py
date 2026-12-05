"""Bind offline v2 evidence and verify the untouched original checkout."""
import hashlib,json,subprocess
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,row):p.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    original=Path('D:/Dev/autohelper')
    manifest=read(original/'backups/v2_baseline_20261204_222112/manifest.json')
    changed=[name for name,entry in manifest['files'].items()
             if not (original/name).is_file() or hashlib.sha256((original/name).read_bytes()).hexdigest()!=entry['sha256']]
    receipt=read(ROOT/'artifacts/v2_single_comparison_20261205_final/single_comparison_receipt.json')
    files=['v2_single_comparison.py','v2_single_worker.py','v2_parallel.py','conversation_v2.py',
           'tests/test_v2_single_comparison.py','tests/test_v2_workflow.py','scripts/check_v2_original_regressions.py']
    row={'checked_at':datetime.now(timezone.utc).isoformat(),'source_sha256':{
        name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
        'v2_tests_passed':44,'fresh_text_inference':receipt,'desktop_input_sent':False,
        'preloading_implemented':False,'cross_question_model_residency_implemented':False,
        'automatic_end_to_end_passed':False,'original_isolation':{'checked_files':len(manifest['files']),
          'changed_original_files':changed,'passed':not changed,
          'original_branch':subprocess.check_output(['git','branch','--show-current'],cwd=original,text=True).strip(),
          'original_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=original,text=True).strip()}}
    regression=read(ROOT/'artifacts/original_audio_regression_check/report.json')
    row['original_regression']={k:regression.get(k) for k in ('passed','state','elapsed_seconds','mechanical_regression_passed','rationale_style_passed','source_unchanged_during_check')}
    write(ROOT/'artifacts/v2_single_pass_validation.json',row)
    path=ROOT/'docs/task_type_handbook/v2_runtime/LATEST_RUN.json';latest=read(path)
    latest.update(state='fixed_ab_single_pass_candidate_ready_not_submitted',v2_tests_passed=44,
        automatic_end_to_end_passed=False,single_pass_measurement='artifacts/v2_single_comparison_20261205_final/single_comparison_receipt.json',
        pdf='output/pdf/task_type_handbook_2026-12-05_v2_single_pass.pdf',pdf_pages=6,
        pdf_sha256=hashlib.sha256((ROOT/'output/pdf/task_type_handbook_2026-12-05_v2_single_pass.pdf').read_bytes()).hexdigest(),
        rendered_and_visually_reviewed_pages=list(range(1,7)),original_isolation=row['original_isolation'],
        original_regression_current=row['original_regression'],preloading_implemented=False)
    write(path,latest)
    print(json.dumps({'isolation':row['original_isolation'],'regression':row['original_regression']},ensure_ascii=False))
    return 0 if not changed else 1
if __name__=='__main__':raise SystemExit(main())
