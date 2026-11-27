"""Fresh local controlled validation; never equated with human preference accuracy."""
import hashlib
import json
from pathlib import Path

FILES=('agent_review_display.py','conversation_task_profile.py','audio_lab/local_reasoner.py','audio_lab/conversation_evidence.py','audio_lab/local_conversation_review.py',
    'audio_lab/direct_delivery_notes.py','audio_lab/gemma_audio_probe.py','audio_lab/anyaudio_delivery_probe.py',
    'audio_lab/paired_delivery_review.py','audio_lab/prosody_comment_cues.py','audio_lab/emotion_features.py',
    'audio_lab/blind_conflict_review.py','audio_lab/independent_conversation_assessment.py',
    'audio_lab/compact_conversation_context.py','conversation_best_effort.py',
    'audio_lab/grounded_refinement.py',
    'audio_lab/conversation_pipeline.py','audio_lab/source_detector_compare.py','audio_lab/source_policy.py',
    'audio_lab/source_activity.py','audio_lab/audit_acoustic_evidence.py','audio_lab/dialogue_turns.py','audio_lab/delivery_features.py',
    'audio_lab/conversation_quality_status.py','conversation_auto.py','conversation_form.py',
    'conversation_replay.py','conversation_listening.py','conversation_partial_capture.py',
    'conversation_capture_evidence.py','conversation_archive_capture.py','conversation_capture_alignment.py','conversation_recovery_adapter.py',
    'conversation_ocr.py','human_mouse.py','isolated_ocr.py','screen_ocr.py','vision.py')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(root):
    root=Path(root);digest=hashlib.sha256()
    try:
        for relative in FILES:digest.update(relative.encode());digest.update((root/relative).read_bytes())
    except OSError:return None
    return digest.hexdigest()


def benchmark_screen(bench,digest):
    empty={'passed':False,'correct':0,'abstained':0,'wrong':0,'total':0}
    try:
        pairs=bench['pairs'];seen=set();groups={};counts={key:{'correct':0,'abstained':0,'wrong':0} for key in ('responsiveness','naturalness','overall')}
        if len(pairs)<24 or bench['total_pairs']!=len(pairs):return empty
        for pair in pairs:
            identity=(pair['conversation'],pair['criterion'])
            if identity in seen or pair['criterion'] not in counts:return empty
            seen.add(identity);groups.setdefault(pair['conversation'],set()).add(pair['criterion'])
            if set(pair['orders'])!={'clean_first','clean_second'}:return empty
            choices=[];uncertain=False
            for order,expected in (('clean_first','A'),('clean_second','B')):
                row=pair['orders'][order];result=row['result']
                item=result['judgments'][pair['criterion']]
                if row['choice']!=item['judgment'] or row['choice'] not in ('A','B','Both Good','Both Bad','Unknown'):return empty
                if result['model']!='qwen3:8b' or result['model_digest']!=digest or result['local_only'] is not True:return empty
                choice=row['choice']
                if order=='clean_second':choice={'A':'B','B':'A'}.get(choice,choice)
                choices.append(choice);uncertain|=item.get('uncertainty')=='high' or choice=='Unknown'
            state='abstained' if uncertain or choices[0]!=choices[1] else 'correct' if choices[0]=='A' else 'wrong'
            counts[pair['criterion']][state]+=1
        totals={key:sum(row[key] for row in counts.values()) for key in ('correct','abstained','wrong')}
        passed=(len(groups)>=8 and all(len(criteria)==3 for criteria in groups.values())
            and totals['wrong']==0 and totals['correct']/len(pairs)>=.8
            and all(row['correct']/sum(row.values())>=.8 for row in counts.values()))
        return {'passed':passed,**totals,'total':len(pairs),'by_criterion':counts}
    except (TypeError,KeyError,ValueError,ZeroDivisionError):return empty


def benchmark_passed(bench,digest):return benchmark_screen(bench,digest)['passed']


def quality_status(root):
    root=Path(root);baselines={}
    for variant,suffix in (('3b',''),('7b','_7b'),('voxtral','_voxtral_bf16')):
        folder=root/('artifacts/conversation_quality_audit'+suffix)
        try:
            audit=json.loads((folder/'audit_report.json').read_text(encoding='utf-8'))
            baselines[variant]={'single_degradation_controls_passed':audit['all_controls_passed'],
                'paired_degradation_controls_passed':audit.get('paired_degradation_controls_passed'),
                'auditory_both_orders_passed':audit.get('auditory_control_both_orders_passed')}
        except (OSError,ValueError,KeyError):baselines[variant]={'state':'no_complete_audit'}
    qualified=False;reason='missing_local_validation_profile';profile={}
    try:
        profile=json.loads((root/'audio_lab/models/conversation_validation.json').read_text(encoding='utf-8'))
        benchmark_path=root/'artifacts/quality_controls_v1/benchmark_report.json'
        bench=json.loads(benchmark_path.read_text(encoding='utf-8'))
        checks=profile['checks'];current=fingerprint(root)
        qualified=bool(current and current==profile['fingerprint']
            and profile['benchmark_sha256']==sha(benchmark_path)
            and profile['model_manifest_sha256']==sha(profile['model_manifest'])
            and profile['source_policy_sha256']==sha(root/'audio_lab/models/source-detectors/pella/source_policy.json')
            and profile['model_name']=='qwen3:8b' and bench['model']=='qwen3:8b'
            and benchmark_passed(bench,profile['model_manifest_sha256'])
            and bench['prompt_sha256']==sha(root/'audio_lab/local_reasoner.py')
            and profile['candidate_workflow_sha256']==sha(profile['candidate_workflow'])
            and profile['form_controls_sha256']==sha(profile['form_controls'])
            and profile['refinement_sha256']==sha(root/'artifacts/quality_controls_v1/refinement_report.json')
            and json.loads((root/'artifacts/quality_controls_v1/refinement_report.json').read_text(encoding='utf-8')).get('passed') is True
            and bench['original_reference_audio_used'] is False and bench['recorded_operator_choices_used'] is False
            and checks['actual_candidate_form_passed'] is True and checks['all_form_options_passed'] is True
            and checks['original_replays_passed'] is True)
        reason='fresh_local_controlled_validation' if qualified else 'stale_or_incomplete_local_validation'
    except (OSError,ValueError,KeyError,TypeError):pass
    return {'state':'local_controls_qualified' if qualified else 'unqualified_for_automatic_dialogue_preferences',
        'qualified':qualified,'reason':reason,'model_name':profile.get('model_name'),
        'model_digest':profile.get('model_manifest_sha256'),'fingerprint':fingerprint(root),'baseline_controls':baselines,
        'scope':'controlled_audio_interventions_and_offline_workflow_not_human_preference_accuracy',
        'human_preference_accuracy_measured':False}
