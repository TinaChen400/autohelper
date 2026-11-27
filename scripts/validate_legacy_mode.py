"""Offline legacy-mode regression and saved-capture replay. No window input."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RELEASE='2026.10.30-R6-live-fixes'
MODULES=[
    'test_ab_handover','test_remote_ratings','test_continuous_runner',
    'test_short_polling','test_observed_segments','test_capture_timing','test_speed_paths',
    'test_terminal_ocr','test_identity_timer_oct22','test_same_rating_dialog',
    'test_quick_delivery_reason','test_localized_delivery','test_terminal_repaint',
    'test_recorded_tail_boundary','test_oct28_sparse_end','test_stop_reliability',
    'test_stop_dashboard','test_single_instance','test_context_reuse',
    'test_ab_naturalness_form','test_form_variants','test_duration_oct22',
    'test_terminal_silence','test_boundary_speed','test_health_monitor',
    'test_manual_submit_wait','test_manual_handover',
]
CASES=[
    ('20261030_132733_297072',True,'Three-second A with previous completed position'),
    ('20261030_134702_575353',True,'One-second B whose first active timer equals duration'),
    ('20261030_121448_850944',True,'Regular A/B-only legacy question'),
    ('20261030_135021_220621',False,'No observed start for short A; must reject'),
    ('20261030_125029_480943',False,'Conflicting raw B durations; must reject'),
]
FILES=('whole.wav','timeline.jsonl','session.json','capture_status.json',
       'end_frame_confirmation.json','capture_end_frame.png','origin_page.png')


def replay_cases():
    from audio_lab.segment_session import segment
    results=[]
    for suffix,accept,label in CASES:
        source=ROOT/'audio_lab/sessions'/('integrated_session_'+suffix)
        item={'session':source.name,'description':label,'expected_accept':accept}
        if not (source/'whole.wav').exists():
            item.update(status='unavailable',passed=False);results.append(item);continue
        originals={name:sha256((source/name).read_bytes()).hexdigest() for name in FILES if (source/name).exists()}
        with tempfile.TemporaryDirectory(prefix='legacy_offline_') as tmp:
            folder=Path(tmp)
            for name in originals:shutil.copy2(source/name,folder/name)
            try:
                value=segment(folder)
                item.update(accepted=True,player_order=value['player_order'],
                            evidence={n:v['sampling_evidence'] for n,v in value['estimates'].items()})
            except ValueError as exc:item.update(accepted=False,reason=str(exc))
        unchanged=all(sha256((source/name).read_bytes()).hexdigest()==digest for name,digest in originals.items())
        item.update(source_unchanged=unchanged,passed=item['accepted']==accept and unchanged)
        results.append(item)
    return results


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/legacy_offline_R6')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    files=('playback.py','workflow.py','integrated_app.py','rating_reader.py',
           'same_rating_dialog.py','justification_content.py','compact_ui.py',
           'audio_lab/observed_segments.py','audio_lab/task_context.py','audio_lab/quick_delivery.py')
    before={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.'+name for name in MODULES])
    with (args.output/'tests.log').open('w',encoding='utf-8') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    replays=replay_cases()
    after={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    report={'release':RELEASE,'at_utc':datetime.now(timezone.utc).isoformat(),
            'scope':'Legacy original audio evaluation: Input/A/B and A/B-only variants.',
            'window_input_sent':False,'live_submission_tested':False,
            'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
            'skipped':len(result.skipped),'capture_replays':replays,
            'source_sha256':after,'code_unchanged_during_validation':before==after,
            'elapsed_seconds':round(time.monotonic()-started,2),
            'passed':result.wasSuccessful() and before==after and all(item['passed'] for item in replays)}
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
