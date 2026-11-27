"""Re-run a saved question without touching the live website or pointer."""
import json,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audio_lab.durable_io import write_json

def main():
    source=ROOT/'artifacts/conversation_auto/20261117_150710_040833'
    output=ROOT/'artifacts/conflict_recovery_20261117'
    output.mkdir(exist_ok=True)
    for name in ('A.wav','B.wav','identity.json','direct_audio_sections.json','conversation_review.json',
                 'phrase_interruption_check.json','question_instructions.json','task_profile.json',
                 'rationale_transcript_observation.json','overall_delivery_review.json'):
        if (source/name).exists():shutil.copy2(source/name,output/name)
    from audio_lab.audio_device_lock import reserve_audio_gpu
    from audio_lab.overall_delivery_review import complete_cached,load_review
    began=time.monotonic()
    with reserve_audio_gpu(timeout=60):result=complete_cached(output,'cuda')
    review=load_review(output,result)
    report={'source':str(source),'real_website_submission':False,'cached_gpu_audio_notes_reused':True,
            'reasoning_seconds':time.monotonic()-began,'review_valid':review is not None,
            'required_keys':result['task_profile']['required_answers']}
    write_json(output/'validation_report.json',report)
    if review is None:raise RuntimeError('Evidence review remains unresolved; no clicks or submission attempted')
    report['choice']=review['choice'];report['rationale']=review['text']
    report['conflict_recovery']=review.get('conflict_recovery')
    cmd=[str(ROOT/'.venv/Scripts/python.exe'),'-m','audio_lab.replay_conversation_form',str(output/'conversation_review.json')]
    proc=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=240)
    (output/'local_replay.log').write_text(proc.stdout+'\n'+proc.stderr,encoding='utf-8')
    report['local_replay_exit_code']=proc.returncode
    if proc.returncode==0:report['local_replay']=json.loads(proc.stdout)
    write_json(output/'validation_report.json',report)
    print(json.dumps(report,ensure_ascii=True),flush=True)
    if proc.returncode:raise RuntimeError('Local UI replay failed; see local_replay.log')

if __name__=='__main__':main()
