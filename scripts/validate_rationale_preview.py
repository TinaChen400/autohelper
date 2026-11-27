"""Saved original GPU check for rationale preview and reasoner lifetime."""
import json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    import audio_lab.overall_delivery_review as review
    from audio_lab.audio_device_lock import reserve_audio_gpu
    from audio_lab.durable_io import write_json
    from conversation_result_preview import rationale_preview
    source=ROOT/'artifacts/conversation_auto/20261119_170257_129531'
    target=ROOT/'artifacts/rationale_preview_validation_20261119';target.mkdir(exist_ok=True)
    for name in ('A.wav','B.wav','identity.json','conversation_review.json','direct_audio_sections.json',
                 'phrase_interruption_check.json','question_instructions.json','task_profile.json'):
        if (source/name).exists():shutil.copy2(source/name,target/name)
    events=[];original=review.request
    def trace(path,data=None,**kwargs):
        if path=='/api/chat':events.append('rationale' if 'text' in data['format']['properties'] else 'comparison_or_audit')
        if path=='/api/generate' and data.get('keep_alive')==0:events.append('unload')
        return original(path,data,**kwargs)
    review.request=trace;began=time.monotonic()
    with reserve_audio_gpu(timeout=60):result=review.complete_cached(target,'cuda')
    record=review.load_review(target,result)
    if record is None:raise RuntimeError('Saved review did not complete; no UI submission attempted')
    if events.count('unload')!=1 or events[-1]!='unload' or 'rationale' not in events:raise RuntimeError('Reasoner lifetime check failed')
    report={'state':'passed','seconds':time.monotonic()-began,'model_events':events,
            'preview':rationale_preview(result),'gpu_audio_notes_reused':True,'real_submission':False}
    write_json(target/'validation_report.json',report);print(json.dumps(report,ensure_ascii=True),flush=True)

if __name__=='__main__':main()
