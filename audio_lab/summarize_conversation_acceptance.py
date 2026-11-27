"""Write a concise acceptance record from completed local-only artifacts."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audio_lab.conversation_quality_status import quality_status,benchmark_screen,sha
from audio_lab.durable_io import write_json


def summarize(workflow):
    workflow=Path(workflow).resolve()
    if not workflow.is_relative_to(ROOT):raise ValueError('Expected workspace artifacts')
    load=lambda path:json.loads(Path(path).read_text(encoding='utf-8'))
    run=load(workflow);review=load(workflow.with_name('conversation_review.json'))
    status=quality_status(ROOT)
    regression=load(ROOT/'artifacts/source_calibration/final_regression_tests.json')
    if regression['failed'] or regression['returncode'] or regression['fingerprint']!=status['fingerprint']:
        raise ValueError('Current regression evidence is missing or stale')
    if run.get('state')!='offline_end_to_end_passed' or not status['qualified']:
        raise ValueError('Current qualified end-to-end test has not passed')
    if review.get('validated_for_live_auto_submit') is not True:
        raise ValueError('Release eligibility was not exercised')
    if any(run.get(key) is not False for key in ('physical_mouse_moved','real_ui_operated','real_submission')):
        raise ValueError('Expected exclusively virtual UI actions')
    form=run['form_replay']
    if form.get('state')!='passed' or form.get('simulated_submit_count')!=1 or form.get('observed_answers')!=run['five_judgments']:
        raise ValueError('Five actual model answers and one virtual Submit are required')
    profile=load(ROOT/'audio_lab/models/conversation_validation.json')
    benchmark=ROOT/'artifacts/quality_controls_v1/benchmark_report.json'
    screen=benchmark_screen(load(benchmark),status['model_digest'])
    policy=load(ROOT/'audio_lab/models/source-detectors/pella/source_policy.json')
    source=policy['heldout_metrics']
    screenshot=ROOT/'artifacts/conversation_controls_offline/real_video_form_recognition.json'
    visual=load(screenshot)
    if len(visual['rows'])!=5 or visual['submit_enabled'] is not True or visual['used_for_audio_judgment'] is not False:
        raise ValueError('Recorded form recognition was not isolated from judging')
    report={
        'created_at':datetime.now(timezone.utc).isoformat(),'state':'offline_end_to_end_passed',
        'processing':'fully_local_no_cloud_audio_upload',
        'workflow_report':str(workflow),'workflow_sha256':sha(workflow),
        'model_report':str(workflow.with_name('conversation_review.json')),
        'five_judgments':run['five_judgments'],
        'replays_verified':[row['id'] for row in run['replays_verified']],
        'all_players_paused':run['all_players_paused'],
        'virtual_playback_clicks':len(run['virtual_mouse_clicks']),
        'simulated_submit_count':form['simulated_submit_count'],
        'physical_mouse_moved':False,'real_ui_operated':False,'real_submission':False,
        'quality_status':status,'controlled_quality_benchmark':screen,
        'source_heldout_controls':{'total':source['total'],
            'correct':source['total']-source['unknown_count']-source['wrong_count'],
            'abstained':source['unknown_count'],'wrong':source['wrong_count'],
            'scope':'20 clips, disjoint speakers and Piper voices; one TTS engine; training overlap unknown'},
        'form_controls_report':profile['form_controls'],'all_form_options_passed':True,
        'recorded_form_recognition':str(screenshot),'used_recorded_selected_answers_for_judging':False,
        'regression_tests':regression,
        'local_models':['Whisper','Silero VAD','ECAPA','UTMOSv2','SigMOS','Pella','qwen3:8b'],
        'reasoning_model_hears_audio_directly':False,
        'human_preference_accuracy_measured':False,'real_remote_ui_acceptance':False,
        'limitations':['Controlled degradations and replay controls do not measure population preference accuracy.',
            'Human/AI labels are model candidates, not proof of recording origin.',
            'Original and recorded operator choices were excluded from benchmark fitting.']}
    target=ROOT/'artifacts/conversation_acceptance_latest.json';write_json(target,report)
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('workflow',type=Path);args=parser.parse_args()
    print(summarize(args.workflow))
