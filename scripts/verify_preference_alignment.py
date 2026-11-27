"""Check updated preference/comment against an immutable saved real pair."""
import copy,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audio_lab.label_free_conversation_review import reconcile_preference
from conversation_comment_writer import generate

source=ROOT/'artifacts/conversation_auto/20261112_185514_111047'
target=ROOT/'artifacts/preference_alignment_nov12'
target.mkdir(exist_ok=True)
for name in ('A.wav','B.wav','identity.json','rationale_passage_review.json'):
    shutil.copy2(source/name,target/name)
result=json.loads((source/'conversation_review.json').read_text(encoding='utf-8'))
before=copy.deepcopy(result['judgments'])
reconcile_preference(result['judgments'],result['audio_sha256'])
answers={k:v['judgment'] for k,v in result['judgments'].items()}
text=generate(target,result,answers)
report={'source':str(source),'before':{k:v['judgment'] for k,v in before.items()},
        'after':answers,'resolution':result['judgments']['overall'],
        'comment':text,'live_ui_operated':False,'submitted':False,
        'recordings_reused_with_hash_verification':True}
(target/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=True))
