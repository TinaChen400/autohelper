"""Create a local release profile only from actual passed offline artifacts."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.conversation_quality_status import benchmark_passed,fingerprint,sha,quality_status
from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parents[1]


def release(workflow,controls):
    workflow=Path(workflow).resolve();controls=Path(controls).resolve()
    if not workflow.is_relative_to(ROOT) or not controls.is_relative_to(ROOT):raise ValueError('Use this workspace offline artifacts')
    load=lambda p:json.loads(p.read_text(encoding='utf-8'))
    run=load(workflow);form=run.get('form_replay',{})
    if run.get('physical_mouse_moved') is not False or run.get('real_ui_operated') is not False or run.get('real_submission') is not False:
        raise ValueError('Expected a real local inference + virtual controls test')
    if form.get('state')!='passed' or form.get('simulated_submit_count')!=1 or form.get('observed_answers')!=run['five_judgments']:
        raise ValueError('Actual current model candidates did not complete five controls and one virtual Submit')
    if form.get('source_kind')!='local_composite_model_candidates':raise ValueError('Fixture answers cannot qualify the model workflow')
    ids={row['id'] for row in run['replays_verified']}
    requests=workflow.with_name('review_replay_requests.json')
    if requests.exists():
        required={f'{player}_judgment_recheck' for player in load(requests).get('players',[])}
        if not required<=ids:raise ValueError('Requested judgment replays were not completed')
    if not {'A_short','B_short','A_long','B_long'}<=ids or run.get('all_players_paused') is not True:
        raise ValueError('Original recording replay checks incomplete')
    all_controls=load(controls)
    if all_controls.get('state')!='passed' or all_controls.get('every_option_exercised') is not True or all_controls.get('total_simulated_submissions')!=4:
        raise ValueError('All form options were not exercised')
    model_report=load(workflow.with_name('conversation_review.json'))
    manifest=Path('D:/.ollama/models/manifests/registry.ollama.ai/library/qwen3/8b')
    digest=sha(manifest)
    if model_report.get('reasoner_model')!='qwen3:8b' or model_report.get('reasoner_digest')!=digest:
        raise ValueError('Local reasoning weights do not match the tested model')
    benchmark=ROOT/'artifacts/quality_controls_v1/benchmark_report.json';bench=load(benchmark)
    if not benchmark_passed(bench,digest):raise ValueError('Independent controlled dialogue benchmark did not pass')
    refinement=ROOT/'artifacts/quality_controls_v1/refinement_report.json'
    if load(refinement).get('passed') is not True:raise ValueError('Bounded recheck regression did not pass')
    policy=ROOT/'audio_lab/models/source-detectors/pella/source_policy.json'
    if load(policy).get('heldout_screening_passed') is not True:raise ValueError('Source model screening did not pass')
    profile={'schema_version':1,'created_at':datetime.now(timezone.utc).isoformat(),
        'fingerprint':fingerprint(ROOT),'model_name':'qwen3:8b','model_manifest':str(manifest),
        'model_manifest_sha256':digest,'benchmark_sha256':sha(benchmark),'source_policy_sha256':sha(policy),
        'refinement_sha256':sha(refinement),
        'candidate_workflow':str(workflow),'candidate_workflow_sha256':sha(workflow),
        'form_controls':str(controls),'form_controls_sha256':sha(controls),
        'checks':{'actual_candidate_form_passed':True,'all_form_options_passed':True,'original_replays_passed':True},
        'scope':'local_controlled_intervention_and_workflow_acceptance',
        'human_preference_accuracy_measured':False,'real_remote_ui_acceptance':False}
    target=ROOT/'audio_lab/models/conversation_validation.json';write_json(target,profile)
    status=quality_status(ROOT)
    if not status['qualified']:raise RuntimeError('Release validation failed: '+status['reason'])
    return status


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('workflow',type=Path);parser.add_argument('controls',type=Path);args=parser.parse_args()
    print(json.dumps(release(args.workflow,args.controls),ensure_ascii=True,indent=2))
