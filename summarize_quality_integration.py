import hashlib,json
from pathlib import Path
from audio_lab.benchmark_provenance import provenance
from audio_lab.conversation_quality_status import benchmark_screen
root=Path(__file__).resolve().parent;folder=root/'artifacts/quality_integration_20261030_093005'
report=json.loads((folder/'benchmark_report.json').read_text())
digests={order['result']['model_digest'] for pair in report['pairs'] for order in pair['orders'].values()}
if len(digests)!=1:raise RuntimeError('Model changed during evaluation')
digest=digests.pop();screen=benchmark_screen(report,digest)
baseline=json.loads((root/'artifacts/quality_controls_v1/benchmark_report.json').read_text())
summary={'scope':'frozen_controlled_audio_interventions_not_human_preference_accuracy','fresh_model_requests':48,
         'baseline_correct_pairs':baseline['correct_pairs'],'new_correct_pairs':report['correct_pairs'],'total_pairs':report['total_pairs'],
         'screen':screen,'baseline_screen':benchmark_screen(baseline,digest),'model_digest':digest,'provenance_recorded_after_run':provenance(root,digest),
         'original_reference_audio_used':False,'recorded_operator_choices_used':False,
         'production_preference_accuracy_validated':False,'auto_submit_enabled':False}
(folder/'quality_result.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps({'baseline':summary['baseline_correct_pairs'],'current':summary['new_correct_pairs'],'screen':screen}))
