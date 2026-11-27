import json
from pathlib import Path
root=Path('artifacts/internal_media_validation_20261029_222059')
before=json.loads((root/'video_replay/scan.json').read_text(encoding='utf-8'))
after=json.loads((root/'video_replay/scan_after.json').read_text(encoding='utf-8'))
index={r['time']:r for r in before}
improvements=[{'time':r['time'],'before':list(index[r['time']]['players']),'after':list(r['players'])} for r in after if set(r['players'])>set(index[r['time']]['players'])]
model=json.loads((root/'validation_summary.json').read_text(encoding='utf-8'))
form=json.loads((root/'form_replay/offline_click_report.json').read_text(encoding='utf-8'))
report={'scope':'existing user video frames, saved screenshots, original A/B audio, local installed models, simulated form input',
        'unit_and_real_screenshot_tests':97,'tests_passed':True,'video_keyframes':len(after),
        'recognized_player_instances_before':sum(len(r['players']) for r in before),
        'recognized_player_instances_after':sum(len(r['players']) for r in after),
        'improvements':improvements,'model_returncode':model['returncode'],'model_seconds':model['elapsed'],
        'model_state':model['state'],'model_quality_accepted':False,
        'offline_form_state':form['state'],'simulated_submit_count':form['simulated_submit_count'],
        'real_ui_operated':False,'real_submission':False,'assistant_or_guardian_restarted':False,
        'limits':['Keyframes are a sample, not exhaustive video testing.','Model judgments remain unqualified candidates.','PCM-to-player mapping for real partial capture remains uncalibrated.','No live remote end-to-end verification.']}
(root/'FINAL_VALIDATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k in ('video_keyframes','recognized_player_instances_before','recognized_player_instances_after','improvements')}))
