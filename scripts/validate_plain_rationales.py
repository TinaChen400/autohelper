"""Rejudge saved questions and validate plain rationales without live UI."""
import json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audio_lab.durable_io import write_json

def main():
    from audio_lab.overall_delivery_review import complete_cached,load_review
    from audio_lab.audio_device_lock import reserve_audio_gpu
    from conversation_comment_writer import recent_comments
    output=ROOT/'artifacts/plain_rationale_validation_20261119';output.mkdir(exist_ok=True)
    sources=['20261118_160538_551722','20261118_152543_626051','20261118_151958_058187']
    history=recent_comments(ROOT/'artifacts/conversation_auto'/'new_question',limit=20)
    for i,text in enumerate(history):
        p=output/f'history_{i:02}';p.mkdir(exist_ok=True)
        write_json(p/'grounded_comment.json',{'text':text,'history_only':True})
    rows=[]
    for name in sources:
        source=ROOT/'artifacts/conversation_auto'/name;target=output/name;target.mkdir(exist_ok=True)
        for filename in ('A.wav','B.wav','identity.json','conversation_review.json','direct_audio_sections.json',
                         'phrase_interruption_check.json','question_instructions.json','task_profile.json'):
            if (source/filename).exists():shutil.copy2(source/filename,target/filename)
        start=time.monotonic()
        with reserve_audio_gpu(timeout=60):result=complete_cached(target,'cuda')
        review=load_review(target,result)
        row={'source':name,'state':'passed' if review else 'unresolved','real_submission':False,
             'gpu_audio_notes_reused':True,'seconds':time.monotonic()-start}
        if review:row.update(choice=review['choice'],text=review['text'])
        rows.append(row);write_json(output/'report.json',rows)
        print(json.dumps(row,ensure_ascii=True),flush=True)
    if any(r['state']!='passed' for r in rows):raise RuntimeError('Some saved reviews remain unresolved')

if __name__=='__main__':main()
