"""Real local inference + accelerated virtual players. No desktop interaction."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from conversation_listening import initial_replays,suspicious_replays,judgment_replays
from conversation_replay import ReplayDriver
from tests.conversation_replay_fake import VirtualPlayers
from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parents[1]


def main():
    from audio_lab.local_service import ensure_service
    ensure_service(ROOT)
    destination=ROOT/'artifacts'/'conversation_workflow_offline'/datetime.now().strftime('%Y%m%d_%H%M%S')
    destination.mkdir(parents=True)
    source=ROOT/'artifacts'/'conversation_offline_full'
    manifest=json.loads((source/'clip_manifest.json').read_text(encoding='utf-8'))
    for name in ('A','B'):shutil.copyfile(source/(name+'.wav'),destination/(name+'.wav'))
    write_json(destination/'input_provenance.json',manifest)
    flow=VirtualPlayers(manifest['page_duration_seconds'])
    driver=ReplayDriver(flow,initial_replays(flow.durations),lambda:flow.now)
    log=(destination/'model.log').open('w',encoding='utf-8')
    process=subprocess.Popen([str(ROOT/'audio_lab/.venv_gpu/Scripts/python.exe'),str(ROOT/'audio_lab/conversation_pipeline.py'),str(destination)],
        stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    log.close();started=time.monotonic();source_added=False;judgment_added=False
    try:
        while process.poll() is None or driver.pending or ((destination/'review_replay_requests.json').exists() and not judgment_added):
            if time.monotonic()-started>360:raise RuntimeError('离线模型测试超时。')
            if process.poll() not in (None,0):raise RuntimeError('模型流程失败，查看 model.log。')
            evidence_path=destination/'source_evidence_ready.json'
            if not source_added and evidence_path.exists():
                driver.extend(suspicious_replays(json.loads(evidence_path.read_text(encoding='utf-8')),flow.durations))
                source_added=True
            judgment_path=destination/'review_replay_requests.json'
            if not judgment_added and judgment_path.exists():
                driver.extend(judgment_replays(json.loads(judgment_path.read_text(encoding='utf-8')),flow.durations));judgment_added=True
            if driver.pending:driver.tick();flow.advance(.5)
            time.sleep(.015)
        if process.returncode:raise RuntimeError('模型流程失败，查看 model.log。')
        if not source_added:raise RuntimeError('未生成来源检测证据。')
        result=json.loads((destination/'conversation_review.json').read_text(encoding='utf-8'))
        report={'scope':'real_local_audio_inference_with_virtual_web_players','physical_mouse_moved':False,
            'real_ui_operated':False,'real_submission':False,'wall_seconds':time.monotonic()-started,
            'replays_verified':driver.completed,'virtual_mouse_clicks':flow.clicks,'virtual_mouse_trajectories':flow.motions,
            'all_players_paused':all(not x['playing'] for x in flow.players.values()),
            'model_state':result['state'],'local_short_long_passes':result['separate_short_long_passes'],
            'five_judgments':{k:v['judgment'] for k,v in result['judgments'].items()},
            'fill_submit_allowed':result['state']=='ready' and result['validated_for_live_auto_submit'],
            'reference_answers_used_for_model':False,'state':'orchestration_passed_quality_gate_blocked'}
        if not report['all_players_paused']:raise RuntimeError('虚拟播放器复听结束后没有全部暂停。')
        from audio_lab.replay_conversation_form import replay_form
        form=replay_form(destination/'conversation_review.json')
        report['form_replay']=form
        report['wall_seconds']=time.monotonic()-started
        report['state']='offline_end_to_end_passed' if form['state']=='passed' and report['fill_submit_allowed'] else 'orchestration_passed_quality_gate_blocked'
        write_json(destination/'workflow_report.json',report)
        print(json.dumps({'report':str(destination/'workflow_report.json'),
            'verified_replay_ids':[r['id'] for r in driver.completed],
            'model_state':result['state'],'wall_seconds':report['wall_seconds'],'real_submission':False},indent=2),flush=True)
    finally:
        if process.poll() is None:
            from model_process import stop_owned_tree
            stop_owned_tree(process)


if __name__=='__main__':main()
