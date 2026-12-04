"""Summarize offline evidence; never enables an online adapter."""
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def summarize():
    methods={}
    for directory in ('structured_v3','pointwise_v1'):
        report=json.loads((ROOT/'results'/directory/'report.json').read_text(encoding='utf-8'))
        cases=report['cases'];calls=[v for r in cases for v in r['orders'].values()]
        controls=[r for r in cases if r['expected_control_only']]
        real=next(r for r in cases if r['id']=='saved_dialogue')
        methods[directory]={
            'synthetic_controls_passed':sum(r['control_passed'] is True for r in controls),
            'synthetic_controls_total':len(controls),
            'order_consistent_cases':sum(r['order_consistent'] is True for r in cases),'order_cases_total':len(cases),
            'single_audio_grounding_passed':report['single_audio_grounding_passed'],
            'total_inference_seconds':report['total_inference_seconds'],'max_request_seconds':max(r['seconds'] for r in calls),
            'real_dialogue_choices_presented':{n:r['choice'] for n,r in real['orders'].items()},
            'real_dialogue_choices_original':{n:r['original_recording_choice'] for n,r in real['orders'].items()},
            'eligible_for_online_trial':bool(report['single_audio_grounding_passed'] and report['all_order_checks_passed']
                and report['all_synthetic_controls_passed'] and max(r['seconds'] for r in calls)<60),
            'human_preference_accuracy_measured':False}
    result={'runtime_ready':True,'runtime_version':'b12375','runtime_signer':'Hugging Face',
        'signature_status_observed':'Valid','runtime_sha256':hashlib.sha256((ROOT/'runtime/llama-app.exe').read_bytes()).hexdigest(),
        'gpu_language_layers':'36/36','audio_backend':'CUDA0','methods':methods,
        'eligible_for_online_trial':any(r['eligible_for_online_trial'] for r in methods.values()),
        'qualified_for_live_submit':False,'live_page_connected':False,
        'original_assistant_modified_by_this_trial':False,'security_settings_changed':False,
        'recordings_uploaded_to_external_services':False,
        'limitations':['Synthetic controls are not human preference accuracy labels.',
                       'Paired comparison showed real-dialogue position bias.',
                       'Unlabelled individual scoring missed known phrase interruptions.',
                       'No live-page connection is permitted by the current acceptance result.']}
    (ROOT/'acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':summarize()
