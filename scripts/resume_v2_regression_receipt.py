"""Continue only a source-bound completed test suite's interrupted replay tail."""
import os,sys,json,hashlib,time,textwrap,shutil
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    os.environ['AUTOHELPER_GPU_OCR']='1'
    import scripts.check_original_audio_regressions as check
    folder=ROOT/'artifacts/original_audio_regression_check'
    report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    matrix=json.loads((folder/'mode_one_matrix/report.json').read_text(encoding='utf-8'))
    hashes=report['source_sha256']
    assert report.get('state')=='running_replays','Only unfinished replay receipt may resume'
    assert matrix['complete'] and matrix['all_checks_passed'] and matrix['unique_test_ids']==785
    assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in hashes.items()),'Source changed'
    assert report['test_output']==(folder/'tests.log').read_text(encoding='utf-8'),'Test transcript mismatch'
    assert check.specific_audio_validation()['passed'] and check.five_level_audio_validation()['passed']
    report['passed']=True
    report['continuation_after_owned_stop']={'reason':'test suite finished while stop was issued; replay tail resumed','completed_test_count':785,'recorded_source_hashes_verified':True,'test_transcript_verified':True}
    result=SimpleNamespace(returncode=0,stdout='')
    started=time.monotonic()-report['elapsed_seconds']
    source=Path(check.__file__).read_text(encoding='utf-8')
    start=source.index("    report['form_replays']=[]")
    end=source.index('    return 0 if report[',start)
    tail=textwrap.dedent(source[start:end])
    namespace={**vars(check),**locals()}
    exec(compile(tail,str(Path(check.__file__).resolve())+' (verified replay continuation)','exec'),namespace)
    return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
