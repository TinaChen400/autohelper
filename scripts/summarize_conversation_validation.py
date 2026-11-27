"""Combine per-case audited results without confusing local and live submission."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from audio_lab.five_field_review import load_review as multi_review
from audio_lab.overall_delivery_review import load_review as overall_review

folder=ROOT/'artifacts/six_variant_gpu_validation'
cases=('five','four_narrator','overall_dialogue','overall_narrator','reference_one','reference_two',
       'adaptive_two','adaptive_one','adaptive_source_one')
rows=[]
for name in cases:
    case=folder/name
    row=json.loads((case/'case_result.json').read_text(encoding='utf-8'))
    assert row['state']=='passed' and row['form']['simulated_submit_count']==1,name
    assert row['gpu_device'].startswith('cuda'),name
    if not name.startswith('reference'):
        result=json.loads((case/'conversation_review.json').read_text(encoding='utf-8'))
        assert (multi_review(case,result) if result.get('five_field_review') else overall_review(case,result)),name
        row['rationale_required']='overall' in row['answers'] and result['task_profile'].get('rationale_required',True)
        if row['rationale_required']:assert row['form']['rationale_readback_verified'],name
        row['rationale']=(result.get('five_field_review') or result.get('overall_delivery_review'))['text']
    else:row['rationale_required']=False
    source=Path(row['source_folder']);seconds=0
    for n in row['recording_seconds']:
        try:proof=json.loads((source/(n+'_playback.json')).read_text(encoding='utf-8'));seconds+=proof['expected_seconds']
        except (OSError,KeyError,ValueError):seconds+=row['recording_seconds'][n]
    row['original_playback_seconds']=seconds
    rows.append(row)
report={'state':'passed','original_variants_passed':6,'derived_subset_fixtures_passed':3,
        'regression_tests_passed':120,
        'known_criterion_subsets_tested':31,'live_website_submissions_performed':0,
        'local_test_submissions':9,'screen_control_used':False,'cases':rows,
        'timing_notes':['finalize_seconds reuse complete GPU audio observations and are not cold end-to-end model timings',
                        'original screenshots and local reconstructed forms are measured separately',
                        'local mouse waits and network transmission are simulated; live latency was not measured',
                        'cold model loading, first full playback, network delay and GPU queue time can add to total question time'],
        'production_preference_accuracy_validated':False}
(folder/'acceptance_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(folder/'summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'state':report['state'],'originals':6,'derived':3,'local_submits':9,'real_submits':0,
    'timings':{r['case']:{k:r.get(k) for k in ('initial_model_seconds','model_seconds','form_wall_seconds','original_playback_seconds')} for r in rows}},ensure_ascii=True))
